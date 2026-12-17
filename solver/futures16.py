"""Independent public futures. Never step the true seat to choose a move.
Hypothetical stop is cash-out of the next played blind, game end or budget.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

import numpy as np
import torch
from front import stop


def key_features(p, index):
    # Reconstruct singleton geometry. Neither row index nor other games enter the hash.
    dims, x, m = p.bank.observe([p.ids[index]])
    h = sha256(b"future16/v1" + bytes(dims) + x + m).hexdigest()[:20].upper()
    return h


def fork(p, rows, phase, draws):
    assert len(rows) > 0 and 1 <= draws <= 256 and phase.isalnum()
    lanes = [p.ids[i] for i in rows]
    keys = [key_features(p, i) for i in rows]
    names = ["F16" + phase + h + f"{d:03d}" for h in keys for d in range(draws)]
    worlds = p.bank.fork(np.repeat(lanes, draws).tolist(), names)
    dims, x, m = p.bank.observe(lanes)
    d2, y, n = worlds.observe(list(range(len(names))))
    if dims != d2:
        return worlds, np.zeros(len(rows), bool), keys
    ok = np.ones(len(rows), bool)
    for b, a in ((y, x), (n, m)):
        expected = np.frombuffer(a, np.uint8).reshape(len(rows), 1, -1)
        observed = np.frombuffer(b, np.uint8).reshape(len(rows), draws, -1)
        ok &= (observed == expected).all((1, 2))
    return worlds, ok, keys


@torch.inference_mode()
def forward(net, p, prev):
    g, cards, c, x, econ, typ, ents = p.tensors(prev.device)
    ids = torch.full((p.n,), 8, device=prev.device)
    mem, enc, _, _ = net.encode_state(
        g, *cards, c, stake_ids=ids, extra_global=x, prev_ctx=prev
    )
    return mem, net.predict_win_prob(mem), enc, econ, typ, ents


@torch.inference_mode()
def value(net, bank, ids, prev):
    from positions import Packed

    q = Packed(bank, ids)
    return forward(net, q, prev)[1].cpu().numpy()


def preview_patch(p, act):
    # In hypothetical continuations only. Keep the current hand if it covers,
    # else use a legal covering selection if one exists.
    import grid16
    from late_hands_u35 import visible

    ix = np.flatnonzero((act[:, 0] == 0) & (np.rint(p.f[:, 13] * 10) == 1))
    if not len(ix):
        return 0
    n, dark = visible(p, ix)
    hints, ok = p.preview(act, ix)
    missed = (
        ~dark
        & (n <= 10)
        & (n > 0)
        & ok[:, -1]
        & (hints[:, -1, 0] > 0.5)
        & (hints[:, -1, 5] < 0.5)
    )
    count = 0
    for size in np.unique(n[missed]):
        moves = grid16.subsets(int(size))
        rows = ix[missed & (n == size)]
        for t in range(0, len(rows), max(1, 65536 // len(moves))):
            section = rows[t : t + max(1, 65536 // len(moves))]
            vals, legal = grid16.grid(
                p.bank, p.shape, [p.ids[i] for i in section], moves
            )
            good = legal & (vals[:, 0] == 1) & (vals[:, 5] > 0.5)
            rank = np.where(good, vals[:, 1], -np.inf).reshape(len(section), len(moves))
            alt = rank.argmax(1)
            revise = np.isfinite(rank.max(1))
            if revise.any():
                act[section[revise]] = np.asarray(moves)[alt[revise]]
                count += int(revise.sum())
    return count
