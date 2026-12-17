"""The control changes gate coverage only. This arm also supplements its
shortlist with a value-ranked reserve. All moves, including new moves, must
beat the baseline in the same two independent blind rollouts as the control."""

from collections import Counter

import after20 as A
import candidate_coverageA as COV
import numpy as np
import plays16 as draw
from candidate_hybridA import (
    Accelerated,
    Judge,
    basic,
    candidate_rows,
    grouped,
    model_path,
    perf_counter,
    predict,
    proposals,
    shade,
    tables,
)
from candidate_hybridA import Strategy as Prior
from front import sha


def recipe():
    spec = COV.recipe()
    spec.name = "skimA"
    spec.span = 48
    spec.quick = 6
    spec.plus = 3

    return spec


def scale(x):
    return (x - x.min()) / max(float(np.ptp(x)), 1.0e-6)


def proposal_set(p, i, cmd, tab, width):
    n = draw.number(p, i)
    base, tags = A.shortlist(p, i, cmd, tab, 16)
    if len(base) == 1:
        return base, tags
    level, price, delta, kind, top, typical, advanced = draw.features(p, i, tab)
    score = np.clip(np.where(tab[:, 4] > 0.5, 0.0, delta), 0, 1.05)
    immediate = scale(score)
    preserve = 0.45 * scale(top) + 0.35 * scale(typical) + 0.20 * scale(advanced)
    split = immediate + 0.24 * preserve
    optimize = 0.36 * immediate + preserve
    played = tab[:, 0].astype(int)
    size = tab[:, 5].astype(int)
    seen = set(map(tuple, base))

    def add(legal, rank, what, reason):
        if not p.legal[i, what] or not legal.any() or len(base) >= width:
            return
        ix = int(np.argmax(np.where(legal, rank, -np.inf)))
        action = draw.play(tab, n, ix, what)
        if tuple(action) not in seen:
            base.append(action)
            tags.append(reason)
            seen.add(tuple(action))

    for k in np.argsort(-price, kind="stable"):
        add((kind == k) & (score > 0), split, 0, "family")
        if level[k] > 1:
            odds = tab[:, 12 + k]
            add(odds > 0, odds + 0.14 * preserve, 1, "plan_family")
    for k in range(1, 6):
        add(size == k, split, 0, "scored_length")
        add(size == k, preserve, 1, "draw_length")
    # Span both outcomes of every single card's membership in the action.
    original = A.index_of_move(cmd)
    for slot in range(n):
        switched = ((played ^ original) & (1 << slot)) > 0
        add(switched, split, 0, "score_member")
        add(switched, preserve, 1, "keep_member")
        add(switched, optimize, 0, "invest_member")
    for k in range(1, 6):
        add(size == k, optimize, 0, "invest_length")
    assert len(base) == len(seen) == len(tags) and len(base) <= width
    return base, tags


def select(menu, record, spec):
    delta = record["value"] - record["value"][0]
    se = record["sigma"] / np.sqrt(record["count"])
    quality = delta - 0.3 * se
    order = [
        int(j)
        for j in np.argsort(-quality, kind="stable")
        if j and record["dead"][j] <= record["dead"][0]
    ]
    use = []
    for kind in (0, 1):
        for j in order:
            if menu[j][0] == kind:
                use.append(j)
                break
    for j in order:
        if len(use) == spec.plus:
            break
        if j not in use:
            use.append(j)
    assert len(use) == len(set(use)) <= spec.plus
    return use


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
        extra = {}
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
            alternatives, reasons = proposal_set(p, i, base[i], tab, spec.span)
            prior = {tuple(x[0]) for x in menus[i] if not x[1]}
            more = [
                (a, g)
                for a, g in zip(alternatives, reasons, strict=True)
                if tuple(a) not in prior
            ]
            if more:
                extra[i] = [base[i].tolist()] + [a for a, g in more]
                records[i]["prescreen"] = dict(
                    candidates=extra[i], roles=["baseline"] + [g for a, g in more]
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
        extra_info = Counter()
        ranked = A.group(net, p, mem, extra, "SUGGEST21", spec.quick, extra_info)
        self.stats.update({"quick/" + k: v for k, v in extra_info.items()})
        for i, result in ranked.items():
            side = records[i]["prescreen"]
            picked = select(extra[i], result, spec)
            side.update(values=result, selected=picked)
            for k in picked:
                a = extra[i][k]
                g = "extra/" + side["roles"][k]
                menus[i].append((a, False))
                records[i]["alternatives"].append(a)
                records[i]["long"].append(False)
                records[i]["labels"].append(g)
            self.stats["appended"] += len(picked)
            self.stats["pool"] += len(extra[i]) - 1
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
                label = records[i]["labels"][records[i]["which"]]
                self.stats["edits"] += 1
                self.stats["picked/" + label] += 1
        return base

    def report(self):
        s = self.stats.copy()
        s.update({"masked/" + k: v for k, v in self.hidden.stats.items()})
        return dict(stats=dict(s), detail=self.log + self.hidden.detail)


class Policy(Accelerated):
    def __init__(self, spec, shared):
        super().__init__(spec, shared, Strategy)
