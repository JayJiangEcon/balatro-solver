"""Experiment composition with explicit priorities and intervention provenance.
This controller has no representation of a seed, a hidden card or a mouse.
Public Acorn score updates are driven by the actions actually returned."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import acorn_clock17 as AO
import candidate_copyB as D
import candidate_hybridA as H
import candidate_incomeA as E
import numpy as np
from front import digest, sha


def components(shop):
    assert not shop
    return [("copy", D), ("combat", H), ("finish", E)]


def fingerprint(r):
    return digest({k: v for k, v in vars(r).items() if k != "extra"})


def build(shop):
    files = [Path(__file__), *AO.files()]
    modes = {}
    for name, m in components(shop):
        plan = m.recipe()
        modes[name] = fingerprint(plan)
        files.extend([Path(m.__file__), *plan.extra])
    out = {}
    for f in files:
        if f.name in out:
            assert out[f.name] == f or sha(out[f.name]) == sha(f)
        else:
            out[f.name] = f
    return SimpleNamespace(
        name="fusionB",
        market=shop,
        parts=modes,
        acorn=AO.signature("score"),
        extra=list(out.values()),
    )


class Policy:
    def __init__(self, spec, decoder):
        assert spec.acorn == AO.signature("score") and spec.acorn["overlay"] is None
        self.parts = {}
        for name, m in components(spec.market):
            cfg = m.recipe()
            assert spec.parts[name] == fingerprint(cfg)
            self.parts[name] = m.Policy(cfg, decoder)
        self.acorn = AO.Online("score")
        self.changes = []
        self.tally = Counter()

    def choose(self, net, p, prev, mem, cmd, tick):
        edited = np.zeros(len(cmd), bool)
        for name, part in [*self.parts.items(), ("acorn", self.acorn)]:
            old = cmd.copy()
            if name == "acorn":
                cmd = part.choose(p, cmd, tick)
            else:
                # Finish proposals only on unmodified PlayHand commands.
                # Suppressed rows are never executed or encoded.
                if name == "finish":
                    cmd[edited] = -1
                cmd = part.choose(net, p, prev, mem, cmd, tick)
                if name == "finish":
                    assert np.all(cmd[edited] == -1)
                    cmd[edited] = old[edited]
            changed = (cmd != old).any(1)
            for j in np.flatnonzero(changed):
                if edited[j]:
                    self.tally["superseded"] += 1
                self.changes.append(
                    dict(
                        i=p.ids[j],
                        t=tick,
                        part=name,
                        old=old[j].tolist(),
                        new=cmd[j].tolist(),
                    )
                )
                self.tally[name] += 1
            edited |= changed
        return cmd

    def report(self):
        reports = {name: item.report() for name, item in self.parts.items()}
        a = self.acorn.result()
        assert not a["holds"]
        assert a["edits"] == [
            {k: v for k, v in x.items() if k != "part"}
            for x in self.changes
            if x["part"] == "acorn"
        ]
        return dict(stats=dict(self.tally), detail=self.changes, parts=reports, acorn=a)
