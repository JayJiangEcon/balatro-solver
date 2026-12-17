"""Use Death as a card improvement option before losing the opportunity.
Zero reorder version. Accept a plain left target and a visible upgraded source.
Do not give up a known covering play, or replace a choice the policy already
uses to resolve a Death card. No hidden identifiers enter the choice."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
from futures16 import fork
from look16 import max_low
from targets19 import check
from transmute16 import clear, direct, legal, objects


def recipe():
    return SimpleNamespace(
        name="copyB",
        last=7,
        special=["Blue", "Purple", "Gold", "Edition"],
        value=dict(Blue=4.0, Purple=3.0, Gold=2.0, Edition=2.25),
        premium=3.0,
        extra=[],
    )


def rank(v, cmd, why, spec):
    target, source = v["hand"][cmd[2]], v["hand"][cmd[3]]
    score = spec.value[why]
    if source["key"] == "m_gold" and why != "Gold":
        score += 1.0
    if source["edition"] and why != "Edition":
        score += 1.25
    if source["key"] in ("m_steel", "m_lucky"):
        score += 0.4
    if source["debuff"]:
        score -= 0.1
    if target["debuff"]:
        score += 0.1
    same = sum(c.get("rank") == target.get("rank") for c in v["hand"] if clear(c))
    if same == 1:
        score += 0.04
    if target["rank"] == source["rank"]:
        score += 0.10
    return score


def recommend(p, i, v, old, spec, stats):
    if v["game"]["ante"] > spec.last:
        return
    opts = []
    for kind, j, c in objects(v):
        if not legal(p, i, kind, j):
            continue
        stats["available/" + str(kind)] += 1
        if [kind, j] == old[:2]:
            return
        target = kind == 11 and old[:2] == [10, j]
        is_pack = kind == 14
        if is_pack and old[0] not in (7, 14):
            continue
        if not is_pack and not target and old[0] not in (0, 1, 7, 14):
            continue
        for cmd, why in check(p, i, kind, j, direct(v)):
            if why not in spec.special:
                continue
            score = rank(v, cmd, why, spec)
            if is_pack and old[0] == 14:
                if score < spec.premium:
                    continue
                key = v["pack"]["cards"][old[1]]["key"]
                if key in ("c_fool", "c_hermit", "c_temperance", "c_soul"):
                    continue
            if not is_pack and not target and score < spec.premium:
                continue
            if old[0] == 0 and cmd[2] in old[2:]:
                continue
            if old[0] == 1 and cmd[2] in old[2:] and cmd[3] not in old[2:]:
                continue
            kind_tag = "sale" if target else "pack" if is_pack else "pocket"
            opts.append((score, cmd, why, kind_tag))
    if opts:
        return max(opts, key=lambda x: x[0])


class Policy:
    def __init__(self, spec, dec):
        self.spec = spec
        self.stats = Counter()
        self.log = []

    def choose(self, net, p, prev, mem, base, tick):
        n = p.f[:, sum(p.w[:6])].astype(int)
        candidates = np.flatnonzero(
            (p.legal[:, 11] | p.legal[:, 14])
            & (n >= 2)
            & np.isin(base[:, 0], [0, 1, 7, 10, 14])
        )
        if not len(candidates):
            return base
        ids = [p.ids[i] for i in candidates]
        switch = {}
        for i, s in zip(candidates, p.bank.views(ids), strict=True):
            if ("c_death" if isinstance(s, str) else b"c_death") not in s:
                continue
            v = json.loads(s)
            if any(c.get("face_down") for c in v["hand"]):
                continue
            q = recommend(p, int(i), v, base[i].tolist(), self.spec, self.stats)
            if q:
                switch[int(i)] = q
        if not switch:
            return base
        rows = [i for i in switch if base[i, 0] == 0]
        if rows:
            x, m = p.preview(base, rows)
            covering = [i for j, i in enumerate(rows) if m[j, -1] and x[j, -1, 5] > 0.5]
            if covering:
                world, ok, _ = fork(p, covering, "COPYSAFE1", 1)
                ix = np.flatnonzero(ok).tolist()
                keep = set()
                if ix:
                    status = world.step(ix, [switch[covering[j]][1] for j in ix])
                    live = [j for j, st in zip(ix, status) if st[0] == 1 and not st[4]]
                    if live:
                        avail, maximal, _ = max_low(world, live)
                        keep = {
                            covering[j]
                            for k, j in enumerate(live)
                            if avail[k] and maximal[k] >= 1.0
                        }
                for i in covering:
                    if i not in keep:
                        self.stats["protected"] += 1
                        switch.pop(i)
        for i, (score, cmd, reason, tag) in switch.items():
            self.log.append(
                dict(
                    i=p.ids[i],
                    t=tick,
                    old=base[i].tolist(),
                    new=cmd,
                    decision=dict(kind=tag, source=reason, score=score),
                )
            )
            self.stats[tag] += 1
            self.stats["source/" + reason] += 1
            self.stats["adopted"] += 1
            base[i] = cmd
        return base

    def report(self):
        return dict(stats=dict(self.stats), detail=self.log)
