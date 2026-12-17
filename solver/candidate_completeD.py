"""Independent high-risk decisions on the last hand.
The discard rule applies if the hand can be paid directly. The resource
rule applies if a direct payment is absent. No new parameter tuning.
"""

from pathlib import Path
from types import SimpleNamespace

import finish81 as L
import resources89 as A


def recipe():
    hold = L.recipe("careful")
    asset = A.config()
    assert hold.root == asset.prior
    names = [Path(L.__file__), Path(A.__file__), *hold.extra, *asset.extra]
    return SimpleNamespace(
        name="completeD",
        prior=asset.prior,
        pay=L.D.C.fingerprint(hold),
        asset=L.D.C.fingerprint(asset),
        extra=[],
    )


class Policy(A.Policy):
    def __init__(self, spec, shared):
        hold = L.recipe("careful")
        asset = A.config()
        assert (spec.pay, spec.asset) == (
            L.D.C.fingerprint(hold),
            L.D.C.fingerprint(asset),
        )
        # Self.spec is required by the inherited final-resource controller.
        super().__init__(asset, shared)
        self.engine = L.Policy(hold, shared)
        self.follow = []

    def choose(self, net, p, prev, mem, cmd, tick):
        for j, lane in enumerate(p.ids):
            if lane in self.pending:
                self.follow.append(
                    dict(i=lane, t=tick, old=cmd[j].tolist(), new=self.pending[lane])
                )
        return super().choose(net, p, prev, mem, cmd, tick)

    def report(self):
        item = super().report()
        hold = self.engine.report()
        before = self.engine.engine.report()
        assert hold["original"] == before["stats"] and item["previous"] == hold["stats"]
        return dict(previous=before, hold=hold, item=item, continuations=self.follow)
