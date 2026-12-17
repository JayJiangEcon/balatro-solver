"""Last-hand posterior over unknown cards under public deck, position and order constraints.
Do not apply to unknown jokers, for which a new deal is not a valid reconstruction."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
from shade16 import action, hidden


def recipe():
    return SimpleNamespace(
        name="shadeA", first=20, next=80, delta=2, margin=5, development=False, extra=[]
    )


class Policy:
    def __init__(self, spec, decoder):
        self.spec = spec
        self.stats = Counter()
        self.detail = []

    def choose(self, net, p, prev, mem, cmd, tick):
        last = np.flatnonzero((cmd[:, 0] == 0) & (np.rint(10 * p.f[:, 13]) == 1))
        self.stats["last"] += len(last)
        for i, n in hidden(p, last):
            self.stats["attempted"] += 1
            a = action(p, i, n, cmd[i], self.spec, self.stats)
            if a:
                self.detail.append(dict(i=p.ids[i], t=tick, **a))
                if a["accepted"]:
                    cmd[i] = a["alternatives"][1]
                    self.stats["edits"] += 1
        return cmd

    def report(self):
        return dict(stats=dict(self.stats), detail=self.detail)
