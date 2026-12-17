from itertools import combinations, islice

import numpy as np


def preview(bank, shape, lane, n, played):
    # Each legal card subset appears at most once. STOP legality is tested
    # even on short hands and on Boss blinds with a compulsory card.
    real = set(played)
    best = None
    seen = 0
    already = None
    h = shape[0]
    for k in range(1, min(5, n) + 1):
        combos = combinations(range(n), k)
        while chunk := list(islice(combos, 1024)):
            commands = [[0, -1, *hand, *([-1] * (5 - k))] for hand in chunk]
            values, masks = bank.pointer([lane] * len(chunk), shape, commands)
            pv = np.frombuffer(values, np.float32).reshape(len(chunk), h + 1, 12)[:, h]
            legal = np.frombuffer(masks, bool).reshape(len(chunk), h + 1)[:, h]
            ok = legal & (pv[:, 0] == 1.0)
            seen += int(ok.sum())
            for j in np.flatnonzero(ok):
                if set(chunk[j]) == real:
                    already = float(pv[j, 5])
            where = np.flatnonzero(ok & (pv[:, 5] == 1.0))
            if len(where):
                ix = int(where[pv[where, 1].argmax()])
                x = float(pv[ix, 1])
                if best is None or x > best[0]:
                    best = (x, commands[ix])
    assert already is not None, (lane, n, played)
    assert (best is not None) or not already
    return seen, already, None if best is None else best[1]
