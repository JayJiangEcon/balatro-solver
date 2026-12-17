"""Before the original policy rerolls or leaves, consider an immediate
Joker or a binding sale-and-purchase. Recover each follow-up against the
new menu. No access to observed later outcomes or any precomputed inventory.
"""

from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import candidate_fusionB as B
import exchange58 as Q
import hazard58 as T
import numpy as np
import torch
from front import digest
from speed16 import Accelerated, bind

R = Q.R


def recipe():
    base = B.recipe()
    plan = SimpleNamespace(
        risk="76d29052ae2cf63c9b2f77792f353fe19624ee7f30f901bed0d6bbf93de47628",
        alarm=0.12,
        limit=2,
        screen=8,
        recheck=32,
        maximum=40,
        depth=2,
        gain=0.02,
        uncertainty=0.4,
        lower=0.005,
        prior=digest({k: v for k, v in vars(base).items() if k != "extra"}),
        extra=[],
    )
    return bind(plan, "exchangeA", micro=128, leaf=128)


def stats_of(row):
    win = np.array(row["mean"])
    live = np.array(row["passes"])
    one = np.array(row["first"])
    n = row["count"]
    gap = win - win[0]
    benefit = (live - live[0]) / n
    uncertainty = np.array(row["sd"]) / np.sqrt(n)
    gain = one - one[0]
    assert np.array_equal(
        live - live[0], np.array(row["gains"]) - np.array(row["losses"])
    )
    return gap, benefit, uncertainty, gain


def first(row):
    v, s, noise, h = stats_of(row)
    order = v + 0.10 * s - 0.15 * noise
    may = (v >= 0.003) & (s >= 0) & (order > 0.005) & np.array(row["valid"])
    return int(np.argmax(np.where(may, order, -np.inf))) if may.any() else 0


def accept(row, spec):
    v, s, noise, h = stats_of(row)
    assert row["depth"] == spec.depth and row["count"] == spec.recheck
    return bool(
        all(row["valid"])
        and v[1] >= spec.gain
        and h[1] >= -1
        and s[1] >= 0
        and v[1] - spec.uncertainty * noise[1] >= spec.lower
    )


def compare(net, dec, p, mem, menus, spec, stats):
    tests = {i: v["plans"] for i, v in menus.items() if len(v["plans"]) <= spec.maximum}
    stats["large"] += len(menus) - len(tests)
    stage = R.batch(net, dec, p, mem, tests, spec.screen, "SWITCH59A", 1, stats)
    keep = {}
    answers = {}
    for i, v in stage.items():
        assert v["valid"][0] and v["depth"] == 1 and v["count"] == spec.screen
        stats["tested"] += 1
        q = first(v)
        answers[i] = dict(trade=menus[i], scan=v, pick=q, approved=False)
        if q:
            keep[i] = [tests[i][0], tests[i][q]]
    proof = R.batch(
        net, dec, p, mem, keep, spec.recheck, "SWITCH59B", spec.depth, stats
    )
    for i, r in proof.items():
        q = answers[i]
        assert r["key"] == q["scan"]["key"] and q["pick"] > 0
        q.update(confirm=r, approved=accept(r, spec))
        stats["verified"] += 1
        stats["changed"] += q["approved"]
    stats["incomplete"] += len(tests) - len(stage) + len(keep) - len(proof)
    return answers


class Practice:
    def __init__(self, spec, decoder):
        self.gate = T.Gate(spec.risk)
        self.spec = spec
        self.dec = decoder
        self.count = Counter()
        self.stats = Counter()
        self.pending = {}
        self.log = []
        self.follow = []
        self.began = perf_counter()

    def choose(self, net, p, prev, mem, cmd, tick):
        s = self.spec
        required = set(self.pending)
        for i, lane in enumerate(p.ids):
            if lane in required:
                j, signature = self.pending.pop(lane)
                status = R.execute_follow(p, i, j, signature, cmd[i])
                self.stats["real/" + status] += 1
                self.follow.append(
                    dict(
                        i=lane,
                        t=tick,
                        from_slot=j,
                        signature=signature,
                        out=status,
                        action=cmd[i].tolist(),
                    )
                )
            if cmd[i, 0] == 4:
                self.count.pop(lane, None)
        assert not self.pending
        rows = [
            int(i)
            for i in np.flatnonzero(np.isin(cmd[:, 0], [5, 6]))
            if p.ids[i] not in required and self.count[p.ids[i]] < s.limit
        ]
        if not rows:
            return cmd
        a = mem[rows]
        pred = net.predict_win_prob(a).cpu().numpy()
        risk = self.gate.evaluate(p, rows, a.cpu().numpy(), pred, cmd[rows, 0])
        chosen = {i: float(t) for i, t in zip(rows, risk, strict=True) if t >= s.alarm}
        self.stats["scored"] += len(rows)
        if not chosen:
            return cmd
        menus = Q.proposals(p, cmd, list(chosen), self.stats)
        for i in menus:
            self.count[p.ids[i]] += 1
        if not menus:
            return cmd
        results = compare(net, self.dec, p, mem, menus, s, self.stats)
        for i, z in results.items():
            x = p.ids[i]
            self.log.append(dict(i=x, t=tick, risk=chosen[i], **z))
            if not z["approved"]:
                continue
            r = z["trade"]
            j = z["pick"]
            plan, slot = r["plans"][j]
            assert r["plans"][0][0] == cmd[i].tolist()
            assert (plan[0] == 9 and slot >= 0) or (plan[0] == 8 and slot == R.NONE)
            cmd[i] = plan
            self.stats["op/" + str(r["source"])] += 1
            if slot >= 0:
                self.pending[x] = (slot, r["signature"][j])
            self.count[x] = s.limit
        if self.stats["tested"] // 60 != self.stats["messages"]:
            self.stats["messages"] = self.stats["tested"] // 60
            print(
                "exchange",
                tick,
                self.stats["tested"],
                self.stats["verified"],
                self.stats["changed"],
                self.stats["steps"],
                round(perf_counter() - self.began, 1),
                flush=True,
            )
        return cmd

    def report(self):
        assert not self.pending
        assert self.stats["tested"] == len(self.log)
        assert self.stats["real/purchase"] + self.stats["real/cancel"] == len(
            self.follow
        )
        return dict(stats=dict(self.stats), detail=self.log, follow=self.follow)


class Policy:
    def __init__(self, spec, decoder):
        self.play = B.Policy(B.recipe(), decoder)
        self.market = Accelerated(spec, decoder, Practice)

    def choose(self, net, p, prev, mem, cmd, tick):
        cmd = self.play.choose(net, p, prev, mem, cmd, tick)
        return self.market.choose(net, p, prev, mem, cmd, tick)

    def report(self):
        r = self.market.report()
        r.update(underlying=self.play.report())
        return r
