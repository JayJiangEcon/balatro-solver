"""Select a tactical continuation, rather than assuming a single different
click followed by a return to the old strategy captures its value."""

from time import perf_counter

from front import stop
from futures16 import fork, preview_patch, value
from pressure16 import (
    Judge,
    basic,
    candidate_rows,
    model_path,
    predict,
    spec_for,
    tables,
)


def continue_holding(p, cmd, indices, spec, stats):
    # Preserve the two-hand fallback on seats with no further discards.
    rows = [
        i
        for i in indices
        if cmd[i, 0] in (0, 1)
        and (round(10 * p.f[i, 13]) > 2 or round(10 * p.f[i, 14]) > 0)
    ]
    active = tables(p, rows, spec.draws)
    stats["hyp_advice"] += len(active)
    for i, q in active.items():
        act, _ = basic(p, i, cmd[i], q, spec.mode)
        cmd[i] = act
    return cmd
