"""Unmodified late hand checks with the extended ordinary battle budget.
No direct access to an opening identifier or hidden state. Single actor; no
confidence-based blending of the separate controller outputs.
"""

from pathlib import Path

import candidate_completeD as C
import candidate_fusionE as E


def recipe():
    base = C.recipe()
    long = E.recipe()
    base.name = "completeE"
    base.before_late = E.D.C.fingerprint(long)
    base.budget = long.budget
    base.extra = list(
        dict.fromkeys([*base.extra, *long.extra, Path(C.__file__), Path(E.__file__)])
    )
    return base


class Policy(C.Policy):
    def __init__(self, spec, shared):
        initial = C.recipe()
        expanded = E.recipe()
        assert spec.name == "completeE" and expanded.budget == spec.budget == 8
        assert spec.before_late == E.D.C.fingerprint(expanded)
        assert all(
            getattr(initial, t) == getattr(spec, t) for t in ("prior", "pay", "asset")
        )
        super().__init__(initial, shared)
        # Replace only the inner, newly created ordinary policy, before its
        # first observation. No old controller instance or memory is mutated.
        assert self.engine.engine.parts["combat"].policy.spec.tries == 3
        self.engine.engine = E.Policy(expanded, shared)
        assert self.engine.engine.parts["combat"].policy.spec.tries == 8
