"""Use only observable consequences of a completed transaction to order
Joker nominations. This is a filter, not a decision rule for purchases.
Compare keeping the current market (before a roll or exit) to each active
purchase and also compare both sides after leaving without a reroll.
"""

import market19 as M
import numpy as np


def evaluate(net, p, memory, menus, stats):
    baseline = ([6] + [-1] * 6, -1)
    compare = {i: [baseline] + v["plans"][1:] for i, v in menus.items()}
    answers = M.bounded(net, p, memory, compare, stats) if compare else {}
    results = {}
    for i, record in answers.items():
        x = np.asarray(record["at_shelf"])
        y = np.asarray(record["on_departure"])
        a = x - x[0]
        b = y - y[0]
        assert (
            len(x) == len(menus[i]["plans"])
            and np.isfinite(a).all()
            and np.isfinite(b).all()
        )
        # Both groupings use the old graph. A purchase cannot benefit from
        # knowing post-reroll inventory, the upcoming deal or the real result.
        value = 0.5 * (a + b)
        results[i] = dict(score=value, allowed=record["allowed"], public=record["key"])
    return results


def retain(result, width, minimum):
    score = np.asarray(result["score"])
    allow = np.asarray(result["allowed"])
    order = np.argsort(-score, kind="stable")
    return [int(j) for j in order if j and allow[j] and score[j] >= minimum][:width]
