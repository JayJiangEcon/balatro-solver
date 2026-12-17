"""Only change complete-subset scoring. Use the original neural pointer, decision gates and hidden-world sampler."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps
from time import perf_counter
from unittest.mock import patch

import all_finish
import last_odds_u35
import numpy as np
import panel
import reorder_u35

TIMES = Counter()


@lru_cache(maxsize=24)
def subsets(n):
    return panel.utilities.subsets(n).tolist()


def grid(bank, shape, rows, moves):
    # Return only the fields actually consumed by search. Selection order is unchanged.
    a, b = bank.finished(rows, shape[0], moves)
    TIMES["plays"] += len(rows) * len(moves)
    TIMES["calls"] += 1
    return np.frombuffer(a, np.float32).reshape(-1, 8), np.frombuffer(b, bool)


def score(bank, shape, rows, commands):
    # two_hands.policy sends batches of states with the same legal candidate template.
    ids = np.asarray(rows)
    start = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    stride = int(start[0]) if len(start) else len(rows)
    assert len(rows) == len(commands) and len(rows) == stride * (len(start) + 1)
    assert not len(start) or np.array_equal(start, np.arange(stride, len(rows), stride))
    body = commands[:stride]
    assert all(
        commands[i : i + stride] == body for i in range(stride, len(rows), stride)
    )
    return grid(bank, shape, rows[::stride], body)


def preview(bank, shape, lane, n, played):
    if n > 12:
        return ORIGINAL_PREVIEW(bank, shape, lane, n, played)
    moves = subsets(n)
    v, m = grid(bank, shape, [lane], moves)
    ok = m & (v[:, 0] == 1.0)
    target = [0, -1, *sorted(played), *([-1] * (5 - len(played)))]
    original = moves.index(target)
    assert ok[original]
    cover = np.flatnonzero(ok & (v[:, 5] == 1.0))
    best = moves[int(cover[v[cover, 1].argmax()])] if len(cover) else None
    return int(ok.sum()), float(v[original, 5]), best


def best_over_permutations(base, shape, n, paths):
    # Original path order, scoring order, first tie, swap and replay code.
    body = subsets(n)
    copies = base.copy([0] * len(paths))
    copies.replay(paths)
    ids = list(range(len(paths)))
    shape2, _, _ = copies.observe(ids)
    assert list(shape2) == list(shape)
    step = max(1, 32768 // len(body))
    best = None
    total = 0
    for start in range(0, len(ids), step):
        group = ids[start : start + step]
        vals, legal = grid(copies, shape, group, body)
        ok = legal & (vals[:, 0] == 1.0)
        total += int(ok.sum())
        good = np.flatnonzero(ok & (vals[:, 5] > 0.5))
        if len(good):
            j = int(good[vals[good, 1].argmax()])
            value = float(vals[j, 1])
            if best is None or value > best["log"]:
                path = paths[group[j // len(body)]]
                best = dict(
                    log=value, actions=[list(q) for q in path] + [body[j % len(body)]]
                )
    return best, total


def timed(fn, label):
    @wraps(fn)
    def call(*a, **kw):
        start = perf_counter()
        out = fn(*a, **kw)
        TIMES[label + "_seconds"] += perf_counter() - start
        TIMES[label + "_calls"] += 1
        return out

    return call


ORIGINAL_PREVIEW = all_finish.preview


@contextmanager
def activate():
    with ExitStack() as stack:

        def use(mod, name, replacement):
            stack.enter_context(patch.object(mod, name, replacement))

        use(panel.decision, "score", score)
        use(last_odds_u35, "bank_values", score)
        use(all_finish, "preview", timed(preview, "last"))
        use(reorder_u35, "best_over_permutations", best_over_permutations)
        use(panel.strongest, "proposal", timed(panel.strongest.proposal, "swaps"))
        use(panel.strongest, "redrawn", timed(panel.strongest.redrawn, "odds"))
        use(panel.decision, "decide", timed(panel.decision.decide, "two"))
        yield
