"""Single extra coverage band on the first unplayed, undiscarded hand
of a blind. The tactical screen, valuation and confirmation are untouched.
No label, future action or old game is consulted here.
"""

import numpy as np

LOW = 0.020
STANDARD = 0.045


class Opening:
    def __init__(self, original):
        self.original = original

    def score(self, p, rows, prob, memory):
        risk = self.original.score(p, rows, prob, memory)
        untouched = (np.rint(p.f[rows, 133:135] * 10) == 0).all(1)
        return np.where(untouched | (risk >= STANDARD), risk, -1.0)


def through(rule, label):
    if label == "frontierF" or label == "reviewE":
        return rule.tactic
    if label == "completeE":
        return rule.engine.engine.parts["combat"].policy
    assert label == "fusionE"
    return rule.parts["combat"].policy


def apply(rule, label):
    t = through(rule, label)
    assert t.spec.tries == 8 and t.spec.threshold == STANDARD and not t.log
    t.spec.threshold = LOW
    t.gate = Opening(t.gate)
    return rule
