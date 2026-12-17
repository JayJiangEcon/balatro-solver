"""Last play in a fully visible hand. Sample only fabricated public worlds with independent streams.
Use a broad screen and fresh head-to-head checks. Never read the live state or its RNG to rank actions.
"""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from late_hands_u35 import subsets


def stream(x, m, offset, n):
    k = sha256(b"U35-public-last-01" + x + m).hexdigest().upper()[:16]
    return ["LAST01" + k + f"{i:03}" for i in range(offset, offset + n)]


def bank_values(bank, shape, rows, acts):
    vals, masks = bank.pointer(rows, shape, acts)
    h = shape[0] + 1
    return np.frombuffer(vals, np.float32).reshape(-1, h, 12)[:, -1], np.frombuffer(
        masks, bool
    ).reshape(-1, h)[:, -1]


def live(s):
    return int(s[0] == 2 or s[3])


def simulate(worlds, ix, acts):
    n = len(acts)
    results = []
    cmds = acts.tolist()
    for start in range(0, len(ix), max(1, 512 // n)):
        chunk = ix[start : start + max(1, 512 // n)]
        pair = worlds.copy(np.repeat(chunk, n).tolist())
        after = pair.step(list(range(n * len(chunk))), cmds * len(chunk))
        if not all(s[4] or s[0] == 2 for s in after):
            raise ValueError("nonterminal in last-hand simulator")
        results.extend(map(live, after))
    return np.asarray(results, dtype=np.int8).reshape(len(ix), n)


def redrawn(bank, lane, original, hand, screen=16, confirm=32):
    assert 1 <= hand <= 12
    shape, x, m = bank.observe([lane])
    seed = stream(x, m, 0, screen + confirm)
    n = len(seed)
    ids = list(range(n))
    draws = bank.fork([lane] * n, seed)
    dim, other, mask = draws.observe(ids)
    if shape != dim or other != x * n or mask != m * n:
        return dict(reason="public_mismatch", proposed=False)
    assert all(s[0] == 1 and not s[4] for s in draws.status())
    body = subsets(hand)
    hints, ok = bank_values(draws, dim, [0] * len(body), body.tolist())
    keep = ok & (hints[:, 0] == 1)
    moves = body[keep]
    hints = hints[keep]
    org = np.flatnonzero((moves == original).all(1))
    assert len(org) == 1 and not hints[:, 5].any()
    index = int(org[0])
    outcomes = simulate(draws, ids[:screen], moves)
    scores = outcomes.sum(0).astype(int)
    alt = int(np.lexsort((np.arange(len(scores)), -hints[:, 1], -scores))[0])
    info = dict(
        key=seed[0][:-3],
        actions=len(moves),
        regular=int(scores[index]),
        max=int(scores[alt]),
        tested=screen * len(moves),
        proposed=False,
        reason="no_signal",
        old=original,
    )
    if scores[alt] <= scores[index]:
        return info
    check = simulate(draws, ids[screen:], moves[[index, alt]])
    gap = check[:, 1] - check[:, 0]
    # The second independent set only verifies one alternative. Unclear comparisons leave the policy untouched.
    enough = gap.sum() >= 3
    info.update(
        other=moves[alt].tolist(),
        old_success=int(check[:, 0].sum()),
        new_success=int(check[:, 1].sum()),
        more=int((gap > 0).sum()),
        less=int((gap < 0).sum()),
        margin=int(gap.sum()),
        reason="improve" if enough else "weak",
        proposed=bool(enough),
        tested=info["tested"] + check.size,
        check=check.tolist(),
    )
    return info
