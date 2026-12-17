from functools import lru_cache
from itertools import combinations
from math import comb


@lru_cache(None)
def cards(n):
    a = [
        [0, -1, *s, *([-1] * (5 - k))]
        for k in range(1, min(5, n) + 1)
        for s in combinations(range(n), k)
    ]
    assert len(a) == sum(comb(n, k) for k in range(1, min(5, n) + 1))
    return a
