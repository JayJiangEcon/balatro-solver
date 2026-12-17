"""Resource and hand policy. Only observations and shadow trials enter a choice.
Actions can be evaluated on arbitrary sampled starts without a special ledger.
"""

from collections import Counter
from types import SimpleNamespace

import candidate_fusionD as D
import numpy as np
import pocket88 as U
import route44 as Q

TYPES = ("target", "planet", "money", "sell_item", "sell_joker")


def config():
    a = D.recipe()
    return SimpleNamespace(
        name="assetD",
        n=48,
        floor=0.002,
        cost=0.35,
        max_per_blind=1,
        prior=D.C.fingerprint(a),
        type_order=TYPES,
        extra=[],
    )


def choices(d):
    return [[d["old"]]] + [
        d["previews"][t]["commands"] for t in TYPES if t in d["previews"]
    ]


def decide(record, spec):
    delta, se, swing = Q.confidence(record)
    assert record["n"] == spec.n
    metric = delta - spec.cost * se
    ok = (
        (np.asarray(record["passes"]) == spec.n) & (swing >= 1) & (metric >= spec.floor)
    )
    return int(np.where(ok, metric, -np.inf).argmax()) if ok.any() else 0


class Policy:
    def __init__(self, cfg, shared):
        from decode16 import Decode
        from speed16 import Reader

        assert cfg.prior == D.C.fingerprint(D.recipe()) and cfg.max_per_blind == 1
        self.engine = D.Policy(D.recipe(), shared)
        self.spec = cfg
        if not hasattr(shared, "_assets89"):
            shared._assets89 = Decode(128), Reader(128)
        self.dec, self.reader = shared._assets89
        self.spent = set()
        self.pending = {}
        self.logs = []
        self.commands = []
        self.stats = Counter()

    def choose(self, net, p, prev, mem, cmd, tick):
        skip = {i: b for i, b in enumerate(p.ids) if b in self.pending}
        assert set(skip.values()) == set(self.pending)
        if skip:
            cmd[list(skip)] = -1
        value = self.engine.choose(net, p, prev, mem, cmd, tick)
        for i, lane in skip.items():
            assert value[i, 0] == -1 and lane in self.spent
            action = self.pending.pop(lane)
            Q.validate(p, i, action)
            value[i] = action
            self.commands.append(dict(i=lane, t=tick, command=action))
            self.stats["followed"] += 1
        for i in np.flatnonzero(value[:, 0] == 2):
            self.spent.discard(p.ids[i])
        probe = U.offers(p, value, self.spent, self.stats)
        if not probe:
            return value
        arms = {i: choices(r) for i, r in probe.items()}
        with self.reader.activate():
            evaluation = Q.measure(
                net,
                self.dec,
                p,
                mem,
                arms,
                "ASSET89",
                self.spec.n,
                self.stats,
                track=True,
            )
        assert probe.keys() == evaluation.keys()
        for i, r in probe.items():
            lane = p.ids[i]
            assert lane not in self.pending and lane not in self.spent
            self.spent.add(lane)
            q = evaluation[i]
            assert q["key"] == r["key"] and len(q["value"]) == len(arms[i])
            pick = decide(q, self.spec)
            self.stats["pools"] += 1
            self.stats["tested_lines"] += len(arms[i])
            self.logs.append(dict(i=lane, t=tick, offer=r, simulation=q, pick=pick))
            if pick:
                assert r["old"] == value[i].tolist() and r["old"] != arms[i][pick][0]
                move, later = arms[i][pick]
                assert move[0] in (9, 10, 11) and later[0] == 0
                value[i] = move
                self.pending[lane] = later
                self.stats["decided"] += 1
        return value

    def report(self):
        z = self.stats
        prior = self.engine.report()
        assert not self.pending and z["decided"] == z["followed"] == len(self.commands)
        assert (
            z["simulated"]
            == z["resolved"]
            == z["replayed"]
            == z["tested_lines"] * self.spec.n
        )
        assert not any(
            z[k] for k in ("projection_diff", "unavailable", "interrupted", "locked")
        )
        return dict(
            stats=dict(z),
            previous=prior["stats"],
            trials=self.logs,
            played=self.commands,
        )
