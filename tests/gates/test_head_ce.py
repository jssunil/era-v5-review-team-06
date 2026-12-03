"""Gate tests for head_ce.py, impl='torch' (CPU), review R02 version."""
import os, sys, numpy as np, torch, json
sys.path.insert(0, os.path.expandvars("$V5_ROOT")); torch.manual_seed(0)
from v5.model.embedding_head import KASCodec, KASHead
from v5.model.head_ce import fused_kas_ce
rng = np.random.default_rng(0); V, W, N = 257, 48, 100
L = rng.integers(1, 33, size=V); rows = np.zeros((V, 32), dtype=np.uint8)
for i, l in enumerate(L): rows[i, :l] = rng.integers(0, 256, size=l)
rows, lens = torch.from_numpy(rows), torch.from_numpy(L)
head = KASHead(rows, lens, W, KASCodec.onehot8192()).train()
with torch.no_grad(): head.unigram.normal_(0, 0.5); head.beta.uniform_(0.5, 1.5); head.tok_u.normal_(0, 0.1)
h0 = torch.randn(N, W) * 3; y = torch.randint(0, V, (N,)); res = {}
def ref(h, softcap=15.0):
    lg = head(h); sc = softcap * torch.tanh(lg / softcap) if softcap > 0 else lg
    return torch.nn.functional.cross_entropy(sc, y)
head.begin_step(); mask = head._row_mask.clone()
for p in head.parameters(): p.grad = None
h1 = h0.clone().requires_grad_(True); l_ref = ref(h1); l_ref.backward()
g_ref = {n: p.grad.clone() for n, p in head.named_parameters()}; gh_ref = h1.grad.clone(); out = {}
for chunk in (7, 32, 100, 512):
    for p in head.parameters(): p.grad = None
    h2 = h0.clone().requires_grad_(True); l = fused_kas_ce(head, h2, y, 15.0, chunk, "torch"); l.backward()
    out[chunk] = {"loss_err": float(abs(l.detach() - l_ref.detach())), "param_grad_maxrel": max(float((p.grad - g_ref[n]).abs().max() / (g_ref[n].abs().max() + 1e-12)) for n, p in head.named_parameters()),
                  "h_grad_maxrel": float((h2.grad - gh_ref).abs().max() / gh_ref.abs().max())}
res["by_chunk"] = out
# softcap 0 (no cap) also matches
for p in head.parameters(): p.grad = None
h3 = h0.clone().requires_grad_(True); l0 = fused_kas_ce(head, h3, y, 0.0, 32, "torch"); l0.backward()      # red-team M8: re-enabled
for p in head.parameters(): p.grad = None
h4 = h0.clone().requires_grad_(True); lg_ = head(h4).float(); l0_ref = torch.nn.functional.cross_entropy(lg_, y); l0_ref.backward()
res["M8_softcap0_loss_err"] = float(abs(l0.detach() - l0_ref.detach())); res["M8_softcap0_hgrad_maxrel"] = float((h3.grad - h4.grad).abs().max() / h4.grad.abs().max())
# M1: no open step in training with dropout -> RAISES; accumulation 4 x (NTP + 2 MTP calls) shares one mask
head.end_step(); raised = False
try: fused_kas_ce(head, h0.clone().requires_grad_(True), y, 15.0, 32, "torch")
except RuntimeError: raised = True
res["R02_M1_no_open_step_raises"] = raised
masks = []
with head.step():
    m0 = head._row_mask
    for acc in range(4):
        for call in range(3):                                   # NTP + 2 MTP depths
            fused_kas_ce(head, h0.clone().requires_grad_(True), y, 15.0, 32, "torch"); masks.append(head._row_mask is m0)
res["R02_M1_12_calls_one_mask"] = all(masks)
# S1: bf16 parameters, 20 chunks: gradient from fp32 accumulation vs fp32-parameter reference
hb = KASHead(rows, lens, W, KASCodec.onehot8192(), tok_dropout=0.0); hb.load_state_dict(head.state_dict()); hb.train()
hb32 = KASHead(rows, lens, W, KASCodec.onehot8192(), tok_dropout=0.0); hb32.load_state_dict(head.state_dict()); hb32.train()
hb.to(torch.bfloat16)
fused_kas_ce(hb, h0.clone().requires_grad_(True), y, 15.0, 5, "torch").backward()
fused_kas_ce(hb32, h0.clone().requires_grad_(True), y, 15.0, 5, "torch").backward()
res["R02_S1_bf16_param_grad_dtype"] = str(hb.tok_c.grad.dtype)
res["R02_S1_bf16_vs_fp32_param_grad_maxrel"] = max(float((p.grad.float() - q.grad).abs().max() / (q.grad.abs().max() + 1e-12)) for (n, p), (m, q) in zip(hb.named_parameters(), hb32.named_parameters()))
# S3: no_grad -> loss only, equals the training-path loss, no gradient state
head.eval()
with torch.no_grad(): lo = fused_kas_ce(head, h0, y, 15.0, 32, "torch")
head.train()
res["R02_S3_nograd_loss_equals"] = float(abs(lo - l_ref.detach()))  # head.eval removes the mask, so compare against eval-mode reference
head.eval(); e = torch.nn.functional.cross_entropy(15.0 * torch.tanh(head(h0) / 15.0), y).detach(); res["R02_S3_nograd_loss_equals"] = float(abs(lo - e)); head.train()
try: fused_kas_ce(head, h0, torch.full((N,), -100), 15.0, 7, "torch"); res["ignore_index_rejected"] = False
except (ValueError, RuntimeError): res["ignore_index_rejected"] = True
print(json.dumps(res, indent=1))
ok = (all(v["loss_err"] < 1e-5 and v["param_grad_maxrel"] < 1e-4 and v["h_grad_maxrel"] < 1e-4 for v in out.values()) and res["R02_M1_no_open_step_raises"] and res["R02_M1_12_calls_one_mask"]
      and res["R02_S1_bf16_param_grad_dtype"] == "torch.bfloat16" and res["R02_S1_bf16_vs_fp32_param_grad_maxrel"] < 5e-2 and res["R02_S3_nograd_loss_equals"] < 1e-5 and res["ignore_index_rejected"] and res["M8_softcap0_loss_err"] < 1e-5 and res["M8_softcap0_hgrad_maxrel"] < 1e-4)
print("GATES_PASS" if ok else "GATES_FAIL")
