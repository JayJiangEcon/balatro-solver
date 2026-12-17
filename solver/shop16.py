import numpy as np


def available(p, i):
    assert p.legal[i, 6]
    actions = [[6] + [-1] * 6]
    if p.legal[i, 5]:
        actions.append([5] + [-1] * 6)
    begin = sum(p.shape[:3])
    slots, vouchers, _ = map(int, p.meta[i])
    for kind, offset in ((8, 0), (22, 0), (12, slots), (13, slots + vouchers)):
        if p.legal[i, kind]:
            for q in np.flatnonzero(p.objects[i, kind]):
                j = int(q) - begin - offset
                assert j >= 0 and j < p.shape[3], (p.meta[i], kind, j, p.shape)
                actions.append([kind, j] + [-1] * 5)
    return actions
