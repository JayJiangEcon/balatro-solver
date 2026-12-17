"""Search only public Jackdaw positions. No use of the original game for branch scoring."""

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from late_hands_u35 import subsets


def local(p, row):
    size = p.f[row, sum(p.w[:6]) : sum(p.w[:7])].astype(int).tolist()
    allowed = []
    for t, width, offset in [(15, size[1], p.h), (17, size[0], 0)]:
        if p.legal[row, t]:
            for j in range(1, width):
                if p.objects[row, t, offset + j]:
                    allowed.append((t, j))
    return size[0], size[1], tuple(allowed)


@lru_cache(maxsize=384)
def orders(n, m, allowed, limit):
    # Left swaps span both directions. Pinned cards are never moved.
    base = (tuple(range(n)), tuple(range(m)))
    seen = {base}
    prior = [(base, ())]
    levels = []
    for depth in range(limit):
        nxt = []
        for key, path in prior:
            for t, j in allowed:
                k = int(t == 15)
                x = list(key[k])
                x[j - 1], x[j] = x[j], x[j - 1]
                state = (key[0], tuple(x)) if k == 1 else (tuple(x), key[1])
                if state in seen:
                    continue
                seen.add(state)
                cmd = (t, j, -1, -1, -1, -1, -1)
                nxt.append((state, path + (cmd,)))
        if not nxt:
            break
        levels.append([list(v) for key, v in nxt])
        prior = nxt
    return levels


def best_over_permutations(base, shape, n, paths):
    width = shape[0] + 1
    body = subsets(n)
    copies = base.copy([0] * len(paths))
    copies.replay(paths)
    ids = np.arange(len(paths), dtype=int)
    shape2, _, _ = copies.observe(ids.tolist())
    assert list(shape2) == list(shape)
    best = None
    total = 0
    for group in np.array_split(ids, 1 + (len(body) * len(paths) - 1) // 8192):
        if not len(group):
            continue
        pp, mm = copies.pointer(
            group.repeat(len(body)).tolist(),
            shape,
            np.tile(body, (len(group), 1)).tolist(),
        )
        v = np.frombuffer(pp, np.float32).reshape(-1, width, 12)[:, -1]
        legal = np.frombuffer(mm, bool).reshape(-1, width)[:, -1] & (v[:, 0] == 1.0)
        total += int(legal.sum())
        good = np.flatnonzero(legal & (v[:, 5] > 0.5))
        if len(good):
            j = good[v[good, 1].argmax()]
            path = int(group[j // len(body)])
            val = float(v[j, 1])
            if best is None or val > best["log"]:
                best = dict(
                    log=val,
                    actions=[list(q) for q in paths[path]]
                    + [body[j % len(body)].tolist()],
                )
    return best, total


def proposal(p, row, seed="VISIBLE1", limit=3):
    n, m, allowed = local(p, row)
    lane = int(p.ids[row])
    live = p.bank
    if not allowed or not (1 <= n <= 12):
        return dict(plan=None, subsets=0, orders=0, reason="size_or_mask")
    public = live.fork([lane], [seed])
    shape, x, mask = public.observe([0])
    # Unpadded row check includes scalar state, entity order, prices, forced target and the legal button mask.
    if (shape, x, mask) != live.observe([lane]):
        return dict(plan=None, subsets=0, orders=0, reason="public_mismatch")
    left = 3 - int(public.status()[0][5])
    assert 1 <= left <= 3
    checked = 0
    perms = 0
    for paths in orders(n, m, allowed, min(left, limit)):
        best, total = best_over_permutations(public, shape, n, paths)
        checked += total
        perms += len(paths)
        if best:
            return dict(
                plan=best["actions"],
                subsets=checked,
                orders=perms,
                reason="covers",
                score=best["log"],
            )
    return dict(plan=None, subsets=checked, orders=perms, reason="not_found")
