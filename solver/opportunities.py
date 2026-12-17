import numpy as np


def inspect(bank, p, cmd, preview):
    if int(round(float(p.f[0, 13]) * 10)) != 1:
        return None
    counts = p.f[0, sum(p.w[:6]) : sum(p.w[:7])].astype(int)
    n, m = map(int, counts[:2])
    hand = p.f[0, p.w[0] : sum(p.w[:2])].reshape(-1, 15)[:n]
    jokers = p.f[0, sum(p.w[:2]) : sum(p.w[:3])].reshape(-1, 19)[:m]
    if np.any(hand[:, 7] > 0.5) or np.any(jokers[:, 0] == 0):
        return dict(kind="hidden")
    assert p.legal[0, 0]
    values, valid = p.preview(np.asarray([cmd], np.int32), np.array([0]))
    assert valid[0, -1] and values[0, -1, 0] == 1.0
    if values[0, -1, 5] > 0.5:
        return dict(kind="covers")
    selected = tuple(int(k) for k in cmd[2:] if k >= 0)
    count, old, other = preview(bank, p.shape, 0, n, selected)
    assert count > 0 and old == 0
    if other is not None and other == cmd:
        raise ValueError("duplicate")
    return dict(
        kind="alternative"
        if other is not None
        else ("can_discard" if p.legal[0, 1] else "no_cover"),
        subsets=count,
        other=other,
    )
