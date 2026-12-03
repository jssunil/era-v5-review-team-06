"""Stand-in for the lab models.kas_v2.correction_row_dropout that v10 / _common.py import.

Production rule (27 Nov fused-CE bug): ONE dropout mask per optimizer step, drawn by KASHead.begin_step() and passed to the kernels as `keep`.
v10 only calls this function when `keep` is None, which would draw a NEW mask per call, so here that case raises."""


def correction_row_dropout(tok_u, *, probability, training, generator=None):
    if not training or probability == 0:
        return tok_u
    raise RuntimeError("KAS head in training mode with dropout needs the step mask: pass keep=(head._row_mask > 0) from an open head step (begin_step())")
