"""Locked challenger including preselected opening or shop treatment."""

import candidate_frontierF as Inner
import integrate116 as V


def recipe():
    return V.build(Inner, True, (3, -0.04))


class Policy(V.Policy):
    def __init__(self, spec, shared):
        super().__init__(spec, shared, Inner)
