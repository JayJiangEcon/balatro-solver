"""A single additional public vote after the existing tactical controller.
Neither a terminal label nor an identifier can be consulted here. Actions
come from the actual battle choices nominated at this very decision.
"""

from collections import Counter
from types import SimpleNamespace

import candidate_completeE as Late
import candidate_fusionE as Early
import couple16
import numpy as np
import opportunity104 as A

POSSIBLE = ("value", "survival", "review")


def setup(label, tags, late):
    assert len(set(tags)) == len(tags) > 0 and set(tags) <= set(POSSIBLE)
    assert type(late) == bool
    source = Late if late else Early
    q = source.recipe()
    return SimpleNamespace(
        name=label,
        promote=tuple(tags),
        extended=late,
        phase=A.PHASE,
        draws=A.DRAWS,
        floor=A.LIMIT,
        prior=Early.D.C.fingerprint(q),
        extra=[],
    )


def border(r):
    if "proof" not in r or r.get("accepted", False):
        return None
    j = r["which"]
    p = r["proof"]
    if r["long"][j] or not all(p["valid"]):
        return None
    assert p["count"] == 36 and j > 0 and r["alternatives"][j] != r["alternatives"][0]
    g = int(p["wins"][1]) - int(p["wins"][0])
    v = float(p["value"][1] - p["value"][0])
    assert g < 3 or v < 0.006
    if g >= 3:
        return "survival"
    if g > 0 and v >= 0.006:
        return "value"
    return None


def classify(r, tags):
    if r.get("accepted", False) or "estimate" not in r:
        return None
    near = border(r)
    if near in tags:
        return near, int(r["which"])
    if "review" not in tags:
        return None
    q = A.nominate(r)
    if q is None or not q[2]:
        return None
    return q[1], q[0]


class Policy:
    def __init__(self, spec, shared):
        self.spec = spec
        source = Late if spec.extended else Early
        prior = source.recipe()
        assert spec.prior == Early.D.C.fingerprint(prior)
        assert spec.phase == A.PHASE and spec.draws == A.DRAWS and spec.floor == A.LIMIT
        self.engine = source.Policy(prior, shared)
        basic = self.engine.engine.engine if spec.extended else self.engine
        self.roll = basic.parts["combat"]
        self.tactic = self.roll.policy
        assert self.tactic.spec.tries == 8
        self.stats = Counter()
        self.answers = []
        self.applied = []
        self.sim = Counter()

    def choose(self, net, p, prev, mem, cmd, tick):
        start = len(self.tactic.log)
        prior = cmd.copy()
        result = self.engine.choose(net, p, prev, mem, cmd, tick)
        ix = {v: j for j, v in enumerate(p.ids)}
        jobs = {}
        nominations = {}
        for r in self.tactic.log[start:]:
            assert r["t"] == tick and r["i"] in ix
            row = ix[r["i"]]
            q = classify(r, self.spec.promote)
            if not q:
                continue
            self.stats["eligible"] += 1
            if result[row].tolist() != r["alternatives"][0] or not np.array_equal(
                result[row], prior[row]
            ):
                self.stats["changed_prior"] += 1
                continue
            assert row not in nominations
            tag, j = q
            assert not r["long"][j] and r["alternatives"][j] != r["alternatives"][0]
            nominations[row] = (r, tag, j)
            if tag in ("missed", "second"):
                jobs[row] = [(r["alternatives"][h], False) for h in (0, j)]
        proofs = {}
        if jobs:
            with self.roll.read.activate():
                proofs = couple16.grouped(
                    net,
                    self.roll.dec,
                    p,
                    mem,
                    jobs,
                    self.spec.phase,
                    self.spec.draws,
                    self.tactic.spec,
                    self.sim,
                )
            assert set(proofs) == set(jobs)
        for row, (r, tag, j) in nominations.items():
            proof = proofs.get(row)
            if proof:
                assert proof["key"] == r["estimate"]["key"]
            approved = proof is None or A.accept(proof)
            self.answers.append(
                dict(
                    i=r["i"],
                    t=tick,
                    decision=tag,
                    proposal=j,
                    proof=proof,
                    approved=approved,
                )
            )
            self.stats["checked/" + tag] += 1
            if approved:
                before = result[row].tolist()
                after = r["alternatives"][j]
                assert (
                    p.legal[row, after[0]]
                    and before == prior[row].tolist()
                    and after != before
                )
                result[row] = after
                self.applied.append(dict(i=r["i"], t=tick, old=before, new=after))
                self.stats["taken/" + tag] += 1
        return result

    def report(self):
        assert not self.sim["projection_diff"] and not self.sim["truncated"]
        assert (
            self.sim["futures"]
            == sum(1 for r in self.answers if r["proof"] is not None)
            * 2
            * self.spec.draws
        )
        return dict(
            earlier=self.engine.report(),
            queries=self.answers,
            changed=self.applied,
            stats=self.stats,
            review=self.sim,
        )
