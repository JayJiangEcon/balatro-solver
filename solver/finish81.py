"""One extra question when the player plans to discard a payable hand.
The policy receives only live data. Past archives, roster, and statistics
only determine which trials the independent test harness schedules.
"""

from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import available77 as V
import candidate_fusionD as D
import next79 as A
import numpy as np
import route44 as Q


def recipe(mode):
    assert mode in ("direct", "careful")
    prior = D.recipe()
    return SimpleNamespace(
        name="payNow" if mode == "direct" else "paySafe",
        direct=mode == "direct",
        initial=16,
        extra_rolls=48,
        margin=0.002,
        cost=0.35,
        limit=1,
        root=D.C.fingerprint(prior),
        extra=[],
    )


def at_risk(v):
    return v["now"] == v["known"] == v["n"] and v["retained"] < v["n"]


def evidence(v, s):
    q, err, swing = Q.confidence(v)
    assert len(q) == 2 and v["n"] == s.extra_rolls
    return bool(
        v["passes"][1] == v["n"]
        and swing[1] >= 1
        and q[1] - s.cost * err[1] >= s.margin
    )


class Policy:
    def __init__(self, spec, shared):
        from decode16 import Decode
        from speed16 import Reader

        self.spec = spec
        base = D.recipe()
        assert D.C.fingerprint(base) == spec.root
        self.engine = D.Policy(base, shared)
        if not hasattr(shared, "_careful81"):
            shared._careful81 = Decode(128), Reader(128)
        self.dec, self.reader = shared._careful81
        self.used = set()
        self.stats = Counter()
        self.history = []
        self.changes = []

    def choose(self, net, p, prev, mem, cmd, tick):
        final = self.engine.choose(net, p, prev, mem, cmd, tick)
        for j in np.flatnonzero(final[:, 0] == 2):
            self.used.discard(p.ids[j])
        eligible = [
            i
            for i, lane in enumerate(p.ids)
            if lane not in self.used and final[i, 0] in (0, 1)
        ]
        if not eligible:
            return final
        spec = self.spec
        start = perf_counter()
        free = np.full_like(final, -1)
        free[eligible] = final[eligible]
        candidates = V.available(p, free, self.stats)
        ready = {}
        for i, e in candidates.items():
            assert p.ids[i] not in self.used
            self.used.add(p.ids[i])
            if e["hands"] == 1 and e["before"][0] == 1:
                ready[i] = e
        if not ready:
            return final
        result = {}
        rows = list(ready)
        for j in range(0, len(rows), 40):
            result.update(
                A.check(
                    p,
                    {r: ready[r] for r in rows[j : j + 40]},
                    "DELAY79",
                    spec.initial,
                    self.stats,
                )
            )
        examine = {
            i: [[ready[i]["before"]], [ready[i]["move"]]]
            for i, v in result.items()
            if at_risk(v)
        }
        check = {}
        if examine and not spec.direct:
            with self.reader.activate():
                check = Q.measure(
                    net,
                    self.dec,
                    p,
                    mem,
                    examine,
                    "SECURE81A",
                    spec.extra_rolls,
                    self.stats,
                    track=True,
                )
            assert set(check) == set(examine)
        for i, r in result.items():
            lane = p.ids[i]
            q = ready[i]
            offer = i in examine
            chosen = offer and (spec.direct or evidence(check[i], spec))
            if i in check:
                assert r["key"] == check[i]["key"]
            self.history.append(
                dict(
                    i=lane,
                    t=tick,
                    current=q,
                    read=r,
                    ext=check.get(i),
                    asked=offer,
                    decided=chosen,
                )
            )
            self.stats["reviewed"] += 1
            self.stats["asked"] += offer
            if chosen:
                assert final[i].tolist() == q["before"]
                self.changes.append(
                    dict(i=lane, t=tick, old=q["before"], new=q["move"])
                )
                final[i] = q["move"]
                self.stats["changes"] += 1
        self.stats["branch_time"] += perf_counter() - start
        return final

    def report(self):
        parts = self.engine.report()
        v = self.stats
        assert not any(
            v[k] for k in ("projection_diff", "unavailable", "interrupted", "locked")
        )
        assert v["branches"] == v["reviewed"] * self.spec.initial * 2
        assert (
            v["simulated"]
            == v["resolved"]
            == v["replayed"]
            == (0 if self.spec.direct else v["asked"] * 2 * self.spec.extra_rolls)
        )
        return dict(
            stats=dict(v),
            original=parts["stats"],
            details=self.history,
            applied=self.changes,
        )
