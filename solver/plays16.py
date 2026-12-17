"""Generate alternative plays and holds from the visible deck multiset.
The nominal next-hand score is a proposal heuristic, not the final evaluator."""

from functools import lru_cache

import numpy as np
from front import native
from futures16 import key_features

HANDS = [
    "flush_five",
    "flush_house",
    "five",
    "straight_flush",
    "four",
    "full_house",
    "flush",
    "straight",
    "three",
    "two_pair",
    "pair",
    "high",
]
DRAWLIB = "c53bd7093db04bdc760d5b9bbcc1875306f8a29f30530a625ab592a3a4b82e4b"


def library():
    return native("draw")


@lru_cache(None)
def commands(n):
    return np.array(
        [
            [-1, -1]
            + [i for i in range(n) if x & (1 << i)][:5]
            + [-1] * max(0, 5 - x.bit_count())
            for x in range(1 << n)
        ],
        np.int32,
    )


def tables(p, rows, worlds=24, verify=False):
    from late_hands_u35 import visible

    if not rows:
        return {}
    n, dark = visible(p, np.asarray(rows))
    ok = [i for j, i in enumerate(rows) if not dark[j] and 1 <= n[j] <= 10]
    if not ok:
        return {}
    views = p.bank.views([p.ids[i] for i in ok])
    keys = [int(key_features(p, i)[:16], 16) for i in ok]
    raw = library().draws(views, keys, worlds, verify)
    ans = {}
    for row, data in zip(ok, raw, strict=True):
        body = np.frombuffer(data, np.float64).reshape(-1, 24)
        if not len(body):
            continue
        assert (
            np.isfinite(body).all()
            and (body[:, 0] > 0).all()
            and (body[:, 3] >= 1).all()
        )
        ans[row] = body
    return ans


def menus(tab, n):
    return commands(n)[tab[:, 0].astype(int)].copy()


def play(tab, n, idx, kind=0):
    a = commands(n)[int(tab[idx, 0])].copy()
    a[0] = kind
    return a.tolist()


def number(p, i):
    return int(p.f[i, sum(p.w[:6])])


def features(p, i, tab):
    # Every slot in the public global hand-level section is used jointly
    # with its individual probability of being available after a replacement.
    a = p.f[i, 30:90].reshape(12, 5)
    levels = np.rint(a[:, 0] * 20)
    chips = np.exp2(a[:, 1]) - 1
    mult = np.exp2(a[:, 2]) - 1
    held = tab[:, 12:24]
    goal = (chips + 24) * mult
    immediate = tab[:, 2] / tab[:, 3]
    known = tab[:, 1].astype(int)
    approx = tab[:, 8]
    mean_log = tab[:, 9]
    expected_pairwise = (
        held * (np.maximum(levels - 1, 0) ** 1.3) * np.log1p(goal)
    ).sum(1)
    return levels, goal, immediate, known, approx, mean_log, expected_pairwise
