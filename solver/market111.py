"""Rank the current Joker offers before the previously validated two-blind
purchase review. Never override a sale that another controller owns. A
transaction must still beat the actor's actual roll or exit in new worlds.
"""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import candidate_exchangeA as B
import market110 as W
import numpy as np
import speed16 as S
from front import digest


def setup(label, parent, bound, threshold):
    assert bound in (1, 2, 3, 5, 40) and threshold in (
        -1.0,
        -0.04,
        -0.02,
        -0.01,
        -0.005,
        0.0,
    )
    base = parent.recipe()
    shop = B.recipe()
    return SimpleNamespace(
        name=label,
        base=base.name,
        cap=bound,
        threshold=threshold,
        primary=digest({k: v for k, v in vars(base).items() if k != "extra"}),
        market=digest({k: v for k, v in vars(shop).items() if k != "extra"}),
        extra=[],
    )


def reduce_offer(r, record, bound, minimum):
    ids = [0] + W.retain(record, bound, minimum) if record else [0]
    if len(ids) == 1:
        return None
    scaled = dict(r)
    for name in ("plans", "signature", "offered", "removed", "prices"):
        assert len(r[name]) == len(r["plans"])
        scaled[name] = [r[name][j] for j in ids]
    return scaled


class Review(B.Practice):
    def choose(self, net, p, prev, mem, cmd, tick):
        original = B.Q.proposals

        def cheaper(packet, act, indices, counter):
            assert packet is p and act is cmd
            menus = original(packet, act, indices, counter)
            values = W.evaluate(net, packet, mem, menus, self.shadow)
            shortlisted = {}
            for i, row in menus.items():
                record = values.get(i)
                subset = reduce_offer(row, record, self.cap, self.minimum)
                self.reviews.append(
                    dict(i=packet.ids[i], t=tick, source=row, values=record)
                )
                if subset is not None:
                    assert row["plans"][0] == subset["plans"][0]
                    shortlisted[i] = subset
                else:
                    self.count[p.ids[i]] += 1
            return shortlisted

        with patch.object(B.Q, "proposals", cheaper):
            return super().choose(net, p, prev, mem, cmd, tick)

    def report(self):
        report = super().report()
        assert not self.shadow["projection"]
        return dict(**report, public=self.reviews, quick=self.shadow)


class Strategy:
    def __init__(self, spec, shared, parent):
        package = setup(spec.name, parent, spec.cap, spec.threshold)
        assert package == spec
        self.base = parent.Policy(parent.recipe(), shared)
        self.layer = S.Accelerated(B.recipe(), shared, Review)
        r = self.layer.policy
        r.cap = spec.cap
        r.minimum = spec.threshold
        r.reviews = []
        r.shadow = Counter()
        self.events = []

    def choose(self, net, p, prev, mem, cmd, tick):
        before = cmd.copy()
        y = self.base.choose(net, p, prev, mem, cmd, tick)
        original = y.copy()
        result = self.layer.choose(net, p, prev, mem, y, tick)
        for j in np.flatnonzero((result != original).any(1)):
            assert np.array_equal(before[j], original[j])
            self.events.append(
                dict(i=p.ids[j], t=tick, old=before[j].tolist(), new=result[j].tolist())
            )
        return result

    def report(self):
        side = self.layer.report()
        return dict(
            parent=self.base.report(),
            transactions=side,
            switches=self.events,
            stats=side["stats"],
        )
