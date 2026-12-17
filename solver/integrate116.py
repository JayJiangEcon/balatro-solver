"""The treatment is fixed in the candidate module, never selected from
in-game progress, deck, seed or the status of any other run."""

from pathlib import Path
from types import SimpleNamespace

import market111 as Q
import opening115 as L
from front import digest


def build(parent, wide, sales):
    assert type(wide) is bool and (wide or sales)
    x = parent.recipe()
    assert x.name in ("frontierF", "completeE", "fusionE")
    q = Q.setup("transaction", parent, *sales) if sales else x
    files = [
        Path(__file__),
        Path(L.__file__),
        Path(Q.__file__),
        Path(parent.__file__),
        *q.extra,
    ]
    if sales:
        assert len(sales) == 2 and sales[0] == 3 and sales[1] == -0.04
    return SimpleNamespace(
        name="strategyG",
        base=x.name,
        wide=wide,
        transaction=bool(sales),
        initial=L.LOW if wide else L.STANDARD,
        standard=L.STANDARD,
        cap=sales[0] if sales else None,
        threshold=sales[1] if sales else None,
        prior=digest({k: v for k, v in vars(q).items() if k != "extra"}),
        extra=[],
    )


class Policy:
    def __init__(self, settings, decoder, parent):
        sales = (settings.cap, settings.threshold) if settings.transaction else None
        assert settings == build(parent, settings.wide, sales)
        if sales:
            q = Q.setup("transaction", parent, *sales)
            self.full = Q.Strategy(q, decoder, parent)
            underlying = self.full.base
        else:
            underlying = self.full = parent.Policy(parent.recipe(), decoder)
        if settings.wide:
            L.apply(underlying, settings.base)

    def choose(self, *args):
        return self.full.choose(*args)

    def report(self):
        return self.full.report()
