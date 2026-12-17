from collections import Counter
from time import perf_counter

import candidate_shadeA as shade
import numpy as np
from battle16 import proposals
from couple16 import grouped
from front import sha
from speed16 import Accelerated, bind
from strategy16 import (
    Judge,
    basic,
    candidate_rows,
    model_path,
    predict,
    spec_for,
    tables,
)


def recipe():
    spec = spec_for("holdA")
    spec.draws = 16
    spec.threshold = 0.072
    spec.tries = 2
    spec.cap = 6
    spec.screen = 16
    spec.confirm = 36
    spec.delta = 3
    spec.minimum = 0.006

    return bind(spec, "hybridA")


class Strategy:
    def __init__(self, spec, decoder):
        assert spec.risk_hash == sha(model_path("combat"))
        self.spec = spec
        self.decoder = decoder
        self.gate = Judge("combat")
        self.stats = Counter()
        self.activated = set()
        self.tries = Counter()
        self.hidden = shade.Policy(shade.recipe(), decoder)
        self.log = []
        self.start = perf_counter()

    def choose(self, net, p, prev, mem, base, tick):
        for j in np.flatnonzero(base[:, 0] == 2):
            self.activated.discard(p.ids[j])
            self.tries.pop(p.ids[j], None)
        self.hidden.choose(net, p, prev, mem, base, tick)
        spec = self.spec
        ix = candidate_rows(p, base)
        fresh = [
            i
            for i in ix
            if p.ids[i] not in self.activated and self.tries[p.ids[i]] < spec.tries
        ]
        risk = predict(self.gate, net, p, mem, fresh)
        req = [
            i
            for i in ix
            if p.ids[i] in self.activated or risk.get(i, -1.0) >= spec.threshold
        ]
        if not req:
            return base
        tabs = tables(p, req, spec.draws)
        menus = {}
        records = {}
        for i, tab in tabs.items():
            lane = p.ids[i]
            a, d = basic(p, i, base[i], tab, spec.mode)
            if lane in self.activated:
                if not np.array_equal(a, base[i]):
                    base[i] = a
                    self.stats["continuation"] += 1
                continue
            options, meta = proposals(p, i, base[i], tab, spec.cap)
            if len(options) < 2:
                continue
            alternatives = [(v, False) for v in options]
            tags = meta["labels"][:]
            if not np.array_equal(a, base[i]):
                alternatives.append((a, True))
                tags.append("hold/" + d["kind"])
            menus[i] = alternatives
            records[i] = dict(
                i=lane,
                t=tick,
                risk=risk[i],
                alternatives=[e[0] for e in alternatives],
                long=[e[1] for e in alternatives],
                top=meta["top"],
                labels=tags,
            )
            self.tries[lane] += 1
            self.stats["tested"] += 1
            if self.stats["tested"] % 100 == 0:
                print(
                    "search",
                    tick,
                    self.stats["tested"],
                    self.stats["edits"],
                    self.stats["steps"],
                    round(perf_counter() - self.start, 1),
                    flush=True,
                )
        if not menus:
            return base
        initial = grouped(
            net, self.decoder, p, mem, menus, "COUPLE1", spec.screen, spec, self.stats
        )
        promising = {}
        for i, r in initial.items():
            g = r["gains"] - r["losses"]
            d = r["value"] - r["value"][0]
            valid = r["valid"] & (g >= 2) & (d >= -0.003)
            priority = (
                d + 0.32 * g / spec.screen - 0.15 * r["sigma"] / np.sqrt(spec.screen)
            )
            k = int(np.where(valid, priority, -np.inf).argmax()) if valid.any() else 0
            records[i].update(estimate=r, which=k)
            self.log.append(records[i])
            if k:
                promising[i] = [menus[i][0], menus[i][k]]
        self.stats["checks"] += len(promising)
        proof = grouped(
            net,
            self.decoder,
            p,
            mem,
            promising,
            "COUPLE2",
            spec.confirm,
            spec,
            self.stats,
        )
        for i, r in proof.items():
            gain = int(r["gains"][1] - r["losses"][1])
            benefit = float(r["value"][1] - r["value"][0])
            accept = r["valid"][1] and gain >= spec.delta and benefit >= spec.minimum
            records[i].update(proof=r, accepted=bool(accept))
            if accept:
                act, mode = promising[i][1]
                base[i] = act
                if mode:
                    self.activated.add(p.ids[i])
                self.stats["long" if mode else "short"] += 1
                self.stats["edits"] += 1
        return base

    def report(self):
        s = self.stats.copy()
        s.update({"masked/" + k: v for k, v in self.hidden.stats.items()})
        return dict(stats=dict(s), detail=self.log + self.hidden.detail)


class Policy(Accelerated):
    def __init__(self, spec, shared):
        super().__init__(spec, shared, Strategy)
