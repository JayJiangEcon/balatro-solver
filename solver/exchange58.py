"""Joker offers the current actor is about to discard at a roll or exit.
Propose the *transaction*, not the sale in isolation. Use no game ID,
rewards, state after the current choice or knowledge of future offers.
"""

import json

import futures16 as F
import numpy as np
import replace16 as V
import routes19 as R
from front import digest


def identity(c):
    return digest(
        {k: c.get(k) for k in ("key", "edition", "stickers", "seal", "rank", "suit")}
    )


def proposals(p, cmd, ids, counters):
    if not ids:
        return {}
    rows = list(map(int, ids))
    assert len(rows) == len(set(rows))
    assert p.legal[rows, 6].all()
    items = {}
    markets = {}
    names = p.bank.views([p.ids[i] for i in rows])
    for i, y in zip(rows, names, strict=True):
        state = json.loads(y)
        assert state["phase"] == "shop" and cmd[i, 0] in (5, 6)
        shelves = state["shop"]["jokers"]
        assert int(p.meta[i, 0]) == len(shelves)
        offers = [
            k for k, t in enumerate(shelves) if (t.get("key") or "").startswith("j_")
        ]
        counters["seen"] += 1
        counters["jokers"] += len(offers)
        if not offers:
            continue
        counters["available"] += 1
        if not (p.legal[i, 9] or any(V.purchasable(p, i, s) for s in offers)):
            continue
        markets[i] = (state, offers)
    menus = V.listing(p, list(markets), 2048)
    for i, menu in menus.items():
        state, offers = markets[i]
        moves = [(cmd[i].tolist(), R.NONE)]
        assert moves[0] in menu
        keys = ["initial"]
        sales = [None]
        hashes = [None]
        costs = [0]
        sellable = {int(h) - p.shape[0] for h in np.flatnonzero(p.objects[i, 9])}
        for choice, target in menu:
            if choice[0] == 8 and choice[1] in offers:
                assert target == R.NONE
                slot = choice[1]
                sold = None
            elif choice[0] == 9 and target in offers:
                assert choice[1] in sellable and not V.purchasable(p, i, target)
                slot = target
                sold = state["jokers"][choice[1]]["key"]
                assert sold and not state["jokers"][choice[1]]["face_down"]
            else:
                continue
            offer = state["shop"]["jokers"][slot]
            assert offer["key"].startswith("j_")
            moves.append((choice, target))
            keys.append(offer["key"])
            sales.append(sold)
            hashes.append(R.key(state, slot))
            costs.append(offer["cost"])
        assert len(moves) == len({(tuple(a), s) for a, s in moves})
        if len(moves) == 1:
            continue
        counters["menu"] += 1
        counters["direct"] += sum(a[0] == 8 for a, s in moves)
        counters["sales"] += sum(a[0] == 9 for a, s in moves)
        items[i] = dict(
            plans=moves,
            signature=hashes,
            offered=keys,
            removed=sales,
            prices=costs,
            age=int(state["game"]["ante"]),
            cash=state["game"]["dollars"],
            slots=state["game"]["joker_slots"],
            stock=len(state["jokers"]),
            source=int(cmd[i, 0]),
        )
    return items
