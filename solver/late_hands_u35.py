from functools import lru_cache
from itertools import combinations

import numpy as np


@lru_cache(maxsize=20)
def subsets(n):
    assert 1 <= n <= 12
    return np.asarray(
        [
            [0, -1, *x, *([-1] * (5 - k))]
            for k in range(1, min(5, n) + 1)
            for x in combinations(range(n), k)
        ],
        np.int32,
    )


def visible(p, ix):
    counts = p.f[ix, sum(p.w[:6]) : sum(p.w[:7])].astype(int)
    n = counts[:, 0]
    m = counts[:, 1]
    h = p.f[ix, p.w[0] : sum(p.w[:2])].reshape(len(ix), p.h, 15)
    jk = p.f[ix, sum(p.w[:2]) : sum(p.w[:3])].reshape(len(ix), p.shape[1], 19)
    dark = ((h[:, :, 7] > 0.5) & (np.arange(p.h) < n[:, None])).any(1) | (
        (jk[:, :, 0] == 0) & (np.arange(p.shape[1]) < m[:, None])
    ).any(1)
    return n, dark
