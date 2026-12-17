"""Separate human-interface research. Edge dragging and post-action scoring
cues are opt-in. A request for a drag consumes the actual blind-selection
command; the caller never receives the resulting unconstrained permutation."""

import json
from collections import Counter

import amber16 as A
import candidate_amberA as J
import mouse16 as M
import numpy as np
import pulse16 as P
from front import digest


class OneCard(P.Model):
    def __init__(self, pre, spec, stats, choice):
        super().__init__(A.roster(pre), spec, stats)
        self.grabbed = None
        if choice:
            j, right = choice
            self.grabbed = A.visible(pre["jokers"][j]), right

    def update(self, v):
        if self.index or not self.grabbed:
            return super().update(v)
        if not A.alive(v):
            self.stats["unsupported"] += 1
            return False
        known, right = self.grabbed
        rest = list(self.start)
        rest.remove(known)
        masks = list(v["jokers"])
        pos = len(masks) - 1 if right else 0
        assert A.side(known) == A.side(masks.pop(pos))
        variants, total = A.assignments(rest, masks, self.spec.cap)
        if not variants:
            self.stats["unmatched"] += 1
            return False
        for cards in variants:
            cards.insert(pos, known)
        self.candidates = variants
        self.count = total
        self.stats["held_inferred"] += 1
        self.stats["initialized"] += 1
        self.stats["initial_worlds"] += len(variants)
        self.weights = A.normalize(np.ones(len(variants)))
        self.report = dict(
            size=len(variants),
            total=total,
            concentration=float(self.weights @ self.weights),
            index=0,
        )
        return True


def recipe(arm):
    assert arm == "score"
    spec = J.recipe()
    spec.name = arm
    spec.cap = 64
    spec.drag = arm in ("grip", "holdscore", "both")
    spec.read = arm in ("light", "both")
    spec.mode = "class" if spec.read else "score"
    spec.pulse_noise = 0.1
    spec.plan = arm not in ("baseline", "grip")
    return spec


class Research:
    def __init__(self, spec, host):
        self.spec = spec
        self.host = host
        self.stats = Counter()
        self.queue = {}
        self.notes = []
        self.models = {}
        self.selections = {}
        self.edits = []

    def apply(self, p, cmd, tick):
        spec = self.spec
        if not tick:
            assert set(p.ids) == set(range(p.n)) and np.all(cmd[:, 0] == 2)
            for i, t in enumerate(p.bank.views(p.ids)):
                v = json.loads(t)
                assert (
                    v["phase"] == "blind_select"
                    and v["blinds"]["Boss"]["key"] == A.BOSS
                )
                hold = M.heuristic(v) if spec.drag else None
                if hold:
                    self.host.hold(i, *hold)
                    self.selections[i] = hold
                    self.stats["grabbed"] += 1
                if spec.plan and A.roster(v):
                    self.models[i] = OneCard(v, spec, self.stats, hold)
            return cmd
        active = [(i, lane) for i, lane in enumerate(p.ids) if lane in self.models]
        if not active:
            return cmd
        views = p.bank.views([j for _, j in active])
        for (i, lane), text in zip(active, views, strict=True):
            v = json.loads(text)
            tr = self.models[lane]
            assert v.get("last_play") is None
            cue = self.host.take(lane)
            if not spec.read and tr.pending and tr.pending[0]:
                assert cue is None
                cue = []
            if not tr.incorporate(v, cue):
                self.models.pop(lane)
                assert lane not in self.queue
                continue
            simulated = tr.project(v)
            baseline = cmd[i].tolist()
            if lane in self.queue:
                rest, layout = self.queue[lane]
                assert layout == digest(A.public(v)["hand"])
                act = rest.pop(0)
                assert J.legal(p, i, act)
                cmd[i] = act
                self.stats["follow"] += 1
                if not rest:
                    self.queue.pop(lane)
            else:
                plan = J.decide(p, i, v, tr, simulated, baseline)
                if plan:
                    actions, detail = plan
                    cmd[i] = actions[0]
                    self.notes.append(
                        dict(
                            i=lane,
                            t=tick,
                            old=baseline,
                            new=cmd[i].tolist(),
                            commands=actions,
                            decision=detail,
                        )
                    )
                    if len(actions) > 1:
                        self.queue[lane] = (
                            actions[1:].copy(),
                            digest(A.public(v)["hand"]),
                        )
                    self.stats["starts"] += 1
                    self.stats["swaps"] += len(actions) - 1
            if baseline != cmd[i].tolist():
                self.edits.append(
                    dict(i=lane, t=tick, old=baseline, new=cmd[i].tolist())
                )
            if not tr.advance(simulated, cmd[i].tolist()):
                self.models.pop(lane)
                assert lane not in self.queue
            elif spec.read and cmd[i, 0] == 0:
                self.host.watch(lane)
        return cmd

    def result(self):
        assert (
            not self.queue
            and not self.host.watching
            and not self.host.cues
            and self.stats["swaps"] == self.stats["follow"]
        )
        assert self.host.committed == self.selections
        return dict(
            holds=self.selections,
            edits=self.edits,
            stats=self.stats,
            commands=self.notes,
        )
