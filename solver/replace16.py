import json

import numpy as np
from futures16 import fork
from shop16 import available


def purchasable(p, i, s):
    return bool(
        0 <= s < int(p.meta[i, 0])
        and p.legal[i, 8]
        and p.objects[i, 8, sum(p.shape[:3]) + s]
    )


def listing(p, rows, limit=28):
    """Return [(command,follow-up shop index or -1)] for each visible exit."""
    from positions import Packed

    if not rows:
        return {}
    result = {r: [(a, -1) for a in available(p, r)] for r in rows}
    views = [json.loads(x) for x in p.bank.views([p.ids[r] for r in rows])]
    need = {}
    sells = []
    for r, v in zip(rows, views, strict=True):
        assert v["phase"] == "shop" and p.legal[r, 6]
        missing = [
            i
            for i, c in enumerate(v["shop"]["jokers"])
            if (c["key"] or "").startswith("j_") and not purchasable(p, r, i)
        ]
        if not missing or not p.legal[r, 9]:
            continue
        need[r] = missing
        for t in np.flatnonzero(p.objects[r, 9]):
            j = int(t) - p.shape[0]
            assert 0 <= j < len(v["jokers"])
            sells.append((r, j))
    if not sells:
        return result
    ids = list(need)
    clone, ok, _ = fork(p, ids, "SWAPMENU1", 1)
    idx = {r: j for j, r in enumerate(ids) if ok[j]}
    use = [(r, s) for r, s in sells if r in idx]
    if not use:
        return result
    test = clone.copy([idx[r] for r, s in use])
    first = [[9, s] + [-1] * 5 for r, s in use]
    post = test.step(list(range(len(use))), first)
    assert all(not status[4] for status in post)
    q = Packed(test, np.arange(len(use)))
    for j, (r, s) in enumerate(use):
        for pos in need[r]:
            if purchasable(q, j, pos):
                result[r].append((first[j], pos))
    # Safeguard unusually large shops. Never drop the original exit.
    return {r: v[:limit] for r, v in result.items()}
