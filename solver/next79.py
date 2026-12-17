"""A public visibility check for giving up a currently payable hand.
Forecast whether the intended discard still leaves a payable hand, without
using the original draw. It is not a forecast of passing with more actions.
"""

from collections import Counter, defaultdict

import futures16 as F
import numpy as np


def check(p, menus, phase, draws, counts, audit=False):
    import grid16
    from late_hands_u35 import visible
    from positions import Packed

    idx = list(menus)
    assert len(idx) * draws <= 1024 and all(menus[i]["before"][0] == 1 for i in idx)
    if not idx:
        return {}
    sims, ok, keys = F.fork(p, idx, phase, draws)
    counts["unavailable"] += int((~ok).sum())
    assert ok.all()
    n = len(idx) * draws
    ids = list(range(n))
    keep = sims.copy(ids)
    if audit:
        back = sims.copy(ids)
    replace = [menus[j]["before"] for j in idx for rep in range(draws)]
    support = [menus[j]["move"] for j in idx for rep in range(draws)]
    reward = keep.step(ids, support)
    paid = np.asarray([s[0] == 2 or s[3] for s in reward], np.int8)
    status = sims.step(ids, replace)
    if audit:
        play = back.copy(ids)
        assert play.replay([[v] for v in support]) == reward and play.hashes(
            ids
        ) == keep.hashes(ids)
        assert back.replay([[v] for v in replace]) == status and back.hashes(
            ids
        ) == sims.hashes(ids)
        counts["replayed"] += 2 * n
    counts["branches"] += 2 * n
    active = [i for i, s in enumerate(status) if s[0] == 1 and not s[4]]
    answered = np.zeros(n, np.int8)
    avail = np.zeros(n, np.int8)
    pot = np.zeros(n, float)
    fill = np.zeros(n, np.int8)
    if active:
        table = Packed(sims, active)
        width, dark = visible(table, np.arange(len(active)))
        groups = defaultdict(list)
        for j, i in enumerate(active):
            if 1 <= width[j] <= 10 and not dark[j] and table.legal[j, 0]:
                groups[width[j]].append(i)
        for size, lanes in groups.items():
            body = grid16.subsets(int(size))
            for s in range(0, len(lanes), 128):
                section = lanes[s : s + 128]
                v, m = grid16.grid(table.bank, table.shape, section, body)
                good = m & (v[:, 0] == 1) & (v[:, 6] < 0.5)
                answered[section] = 1
                avail[section] = (
                    (good & (v[:, 5] > 0.5)).reshape(len(section), -1).any(1)
                )
                pot[section] = (
                    np.where(good, v[:, 4], 0.0).reshape(len(section), -1).max(1)
                )
                counts["scored"] += len(m)
    for i, s in enumerate(status):
        if s[0] == 2 or s[3]:
            answered[i] = avail[i] = 1
            pot[i] = 1.0
            fill[i] = 1
        elif s[4]:
            answered[i] = 1
        else:
            assert s[0] == 1
    out = {}
    for j, r in enumerate(idx):
        sl = slice(j * draws, (j + 1) * draws)
        out[r] = dict(
            key=keys[j],
            n=draws,
            now=int(paid[sl].sum()),
            known=int(answered[sl].sum()),
            retained=int(avail[sl].sum()),
            fraction=float(pot[sl].clip(0, 1).mean()),
            settled=int(fill[sl].sum()),
        )
    return out
