import numpy as np


def max_low(bank, live):
    import grid16
    from late_hands_u35 import visible
    from positions import Packed

    if not len(live):
        return None
    p = Packed(bank, live)
    n, masked = visible(p, np.arange(len(live)))
    left = np.rint(p.f[:, 13] * 10).astype(int)
    valid = (~masked) & (n >= 1) & (n <= 10) & (left > 0) & p.legal[:, 0]
    best = np.zeros(len(live), float)
    # Use one uniform legal template per hand size; debuffed plays count for zero.
    for length in np.unique(n[valid]):
        moves = grid16.subsets(int(length))
        rows = np.flatnonzero((n == length) & valid)
        stride = max(1, 65536 // len(moves))
        for start in range(0, len(rows), stride):
            pos = rows[start : start + stride]
            groups = [p.ids[t] for t in pos]
            vals, allowed = grid16.grid(bank, p.shape, groups, moves)
            legal = allowed & (vals[:, 0] == 1)
            valid[pos] = legal.reshape(len(pos), -1).any(1)
            best[pos] = (
                np.where(legal & (vals[:, 6] < 0.5), vals[:, 4], 0.0)
                .reshape(len(pos), -1)
                .max(1)
            )
    return valid, best, left
