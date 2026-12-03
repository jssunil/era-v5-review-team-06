# ERA V5 code review: Team 6

This repository holds the part of the V5 training code that matches your lab work. It is one of 12 repositories. The rest of the stack comes at the 5 December briefing.

## How to send a review
1. Fork this repository.
2. Change files only in this repository.
3. Open a pull request against main. Start the title with Team 6.
4. In the description: what you found, the test or measurement that shows it, and the fix.

Do not copy private data, keys or personal details into a pull request.

---

# team06-performance: what to review

This folder holds the part of the V5 training code that matches your lab work. Nothing else of the stack is here on purpose.

## Files

- `v5/kernels/kas_head/v10.py` (545 lines)
- `v5/kernels/kas_head/stream.py` (197 lines)
- `v5/kernels/kas_head/_common.py` (152 lines)
- `v5/kernels/kas_head/_dropout.py` (11 lines)
- `v5/kernels/kas_head/__init__.py` (3 lines)
- `v5/kernels/triton_sparse_attn_v2.py` (877 lines)
- `v5/kernels/triton_moe_grouped_gemm.py` (408 lines)
- `v5/kernels/triton_cross_entropy.py` (224 lines)
- `v5/kernels/triton_fused_proj.py` (306 lines)
- `v5/kernels/fixed_kernels.py` (58 lines)

Tests that need only these files: 1:
- `tests/gates/test_head_ce.py`

Helper files that are not part of your review: they are in this folder only so that the test(s) above can run: `v5/model/embedding_head.py`, `v5/model/head_ce.py`, `v5/model/norms.py`, `v5/__init__.py`, `v5/kernels/__init__.py`, `v5/model/__init__.py`.

Run on our side, inside this folder, CPU only (counts only): 1 test file(s): 1 passed, 0 failed, 0 skipped, 0 timed out.
- `tests/gates/test_head_ce.py`: pass (GATES_PASS)

## What we ask you to review: kernel correctness against an fp64 reference, gradcheck, determinism (no atomics), numerics (bf16/tf32), speed and memory, edge shapes.

## The four review items, in this order

1. Correctness: read each file against its own docstring and its tests; say where the code does something the text does not say.
2. Tests: run them; add the edge case that is missing (empty input, length one, the largest id, a second process).
3. Speed: one profile at your own scale; say what dominates.
4. Dtype audit: which tensors are fp32, bf16, fp64; where a cast changes a result.

## What we do NOT ask or tell: where each kernel sits in the model, model shapes, training numbers.

## How to run the tests

Paths that begin with a dollar sign inside the files (`$V5_LAB`, `$V5_BENCH`, `$V5_ROOT`, `$V5_PORTAL`, `$V5_SUPERTOK`, `$V5_EXPERIMENTS`, `$V5_NOTES`, `$HOME`) are PLACEHOLDERS for places on our own machines. Export the variable to your own location, or edit the line; code that reads an environment variable first (for example `V5_TOKENIZER`, `V5_CORPUS_V1`) needs no edit.
Put this folder on the Python path and run a test from inside it:

    cd team06-performance
    PYTHONPATH=. python -m pytest -q tests/gates/<test file>   # or: PYTHONPATH=. python tests/gates/<test file>

Most tests need torch (CPU is enough). GPU scripts under `tests/gpu/` need a CUDA GPU and triton 3.8. A test that imports a module outside this folder cannot run here; those are not included.
If a file ran on our side but not on yours because of a placeholder path, tell us which line; do not guess a value.

MANIFEST.json lists every file with its sha256, its line count, and whether the text was rewritten (machine names and home paths are replaced by placeholders before release).
