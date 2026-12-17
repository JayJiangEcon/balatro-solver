"""Play the final hand with face-down cards. Sample only from PlayerView,
including public sort constraints. No access to the real hand identity, future
draw order, original seed, or evaluation of moves on the actual game."""

from collections import Counter
from types import SimpleNamespace

import numpy as np


def hidden(p, rows):
    if not len(rows):
        return []
    ix = np.asarray(rows, int)
    count = p.f[ix, sum(p.w[:6]) : sum(p.w[:7])].astype(int)
    h = p.f[ix, p.w[0] : sum(p.w[:2])].reshape(len(ix), p.h, 15)
    j = p.f[ix, sum(p.w[:2]) : sum(p.w[:3])].reshape(len(ix), p.shape[1], 19)
    dark = ((h[:, :, 7] > 0.5) & (np.arange(p.h) < count[:, 0, None])).any(1)
    acorn = ((j[:, :, 0] == 0) & (np.arange(p.shape[1]) < count[:, 1, None])).any(1)
    return [
        (int(row), int(count[k, 0]))
        for k, row in enumerate(rows)
        if dark[k] and not acorn[k] and 0 < count[k, 0] <= 10
    ]


def choices(p, i, n):
    import grid16

    acts = grid16.subsets(n)
    _, legal = grid16.grid(p.bank, p.shape, [p.ids[i]], acts)
    return [a for a, b in zip(acts, legal, strict=True) if b]


def direct(p, i, acts, seeds, draws, stats):
    from futures16 import fork

    trial, ok, keys = fork(p, [i], seeds, draws)
    if not ok[0]:
        stats["projection_diff"] += 1
        return None
    score = []
    width = len(acts)
    m = max(1, 640 // width)
    # Execute only on synthetic worlds. The ordinary projected preview would
    # hide these newly sampled faces again, yielding one fixed stand-in.
    for start in range(0, draws, m):
        count = min(draws - start, m)
        fixed = trial.copy(np.repeat(np.arange(start, start + count), width).tolist())
        results = fixed.step(list(range(width * count)), acts * count)
        if not all(s[4] or s[3] or s[0] == 2 for s in results):
            stats["nonterminal"] += 1
            return None
        score.extend([int(s[3] or s[0] == 2) for s in results])
    stats["evaluations"] += len(score)
    stats["draws"] += draws
    return np.array(score, np.int8).reshape(draws, width), keys[0]


def action(p, i, n, baseline, spec, stats):
    opts = choices(p, i, n)
    stats["actions"] += len(opts)
    old = baseline.tolist()
    assert old in opts
    opts.remove(old)
    opts.insert(0, old)
    if len(opts) < 2:
        return None
    start = direct(p, i, opts, "SHADOWHAND1", spec.first, stats)
    if start is None:
        return None
    result, key = start
    total = result.sum(0)
    best = int(total.argmax())
    if not best or total[best] - total[0] < spec.delta:
        return None
    stats["confirm"] += 1
    pair = [old, opts[best]]
    test = direct(p, i, pair, "SHADOWHAND2", spec.next, stats)
    if test is None:
        return None
    assert key == test[1]
    v = test[0]
    d = v[:, 1] - v[:, 0]
    return dict(
        key=key,
        alternatives=pair,
        which=1,
        labels=["network", "posterior"],
        width=len(opts),
        initial=total[[0, best]],
        confirmed=v.sum(0),
        gain=int((d > 0).sum()),
        loss=int((d < 0).sum()),
        accepted=bool(d.sum() >= spec.margin),
    )
