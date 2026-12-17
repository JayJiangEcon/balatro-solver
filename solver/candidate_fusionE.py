"""Single treatment: continue running the same screen past the third query.
Every eligibility condition, card proposal, value, sampler and acceptance
criterion is the one used by fusionD. No history, tag or seed read here.
"""

import candidate_fusionD as D
import trial16

LIMIT = 8


def recipe():
    q = D.recipe()
    q.name = "fusionE"
    q.budget = LIMIT

    return q


class Policy(D.Policy):
    def __init__(self, spec, shared):
        super().__init__(spec, shared)
        q = self.parts["combat"].policy.spec
        assert q.tries == 3 and spec.budget == LIMIT and q.threshold == 0.045
        q.tries = spec.budget
