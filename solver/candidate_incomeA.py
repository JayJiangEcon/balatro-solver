"""Reinvest a hand that would already clear the blind. Research only."""

from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import income22 as I
import settle22 as R
from front import binary, sha
from speed16 import Accelerated, bind


def recipe():
    spec = SimpleNamespace(
        min_gain=1.0,
        samples=8,
        guard=0.01,
        tolerance=0.002,
        source=sha(binary("finish")),
        extra=[],
    )
    return bind(spec, "incomeA", micro=64, leaf=64)


class PolicyImpl:
    def __init__(self, spec, decoder):
        I.library()
        self.spec = spec
        self.stats = Counter()
        self.log = []
        self.start = perf_counter()

    def choose(self, net, p, prev, mem, cmd, tick):
        stats = self.stats
        q = self.spec
        proposals, report = R.propose(p, cmd, stats, q.min_gain)
        if not proposals:
            return cmd
        for i, r in R.confirm(net, p, mem, proposals, q.samples, stats).items():
            entry = report[i]
            tab = entry["projected"]
            slot = R.select(tab, r, q)
            stats["verified"] += 1
            if slot:
                cmd[i] = proposals[i][slot]
                stats["edits"] += 1
                diff = tab[slot] - tab[0]
                for key, k in [
                    ("money", 3),
                    ("item", 4),
                    ("chips", 7),
                    ("mult", 8),
                    ("x", 9),
                    ("permanent", 11),
                    ("levels", 13),
                ]:
                    stats[key] += int(diff[k] > 1.0e-7)
                stats["hand_change"] += int(tab[slot, 1] != tab[0, 1])
            self.log.append(
                dict(
                    i=p.ids[i],
                    t=tick,
                    age=int(round(8 * p.f[i, 10])),
                    proof=r,
                    pick=slot,
                    **entry,
                )
            )
        if tick % 50 == 0:
            print(
                "funds",
                tick,
                stats["positions"],
                stats["edits"],
                round(perf_counter() - self.start, 1),
                flush=True,
            )
        return cmd

    def report(self):
        return dict(detail=self.log, stats=dict(self.stats))


class Policy(Accelerated):
    def __init__(self, spec, decoder):
        super().__init__(spec, decoder, PolicyImpl)
