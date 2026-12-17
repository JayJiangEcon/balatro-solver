"""One visible resource action and a scoring play on the final hand.
No factual draw, receipt, hidden prefix, late outcome or risk label here."""

import json
from collections import Counter, defaultdict

import cpu_assets86 as R
import numpy as np


def offers(p, cmd, used, stats):
    import grid16
    from late_hands_u35 import visible

    left = np.rint(p.f[:, 13] * 10).astype(int)
    pool = np.flatnonzero(
        (left == 1)
        & np.isin(cmd[:, 0], [0, 1, 9, 10, 11])
        & p.legal[:, 0]
        & p.legal[:, [9, 10, 11]].any(1)
    )
    ids = np.asarray([j for j in pool if p.ids[j] not in used], int)
    if not len(ids):
        return {}
    size, dark = visible(p, ids)
    items = defaultdict(list)
    ready = []
    plan = {}
    for j, n, d in zip(ids, size, dark):
        if not d and 1 <= n <= 10:
            items[int(n)].append(int(j))
    for h, group in items.items():
        moves = R.R.cards(h)
        a, b = grid16.grid(p.bank, p.shape, [p.ids[j] for j in group], moves)
        ok = b & (a[:, 0] == 1) & (a[:, 6] < 0.5) & (a[:, 5] > 0.5)
        easy = ok.reshape(len(group), -1).any(1)
        ready.extend(j for j, pay in zip(group, easy) if not pay)
        stats["plain"] += len(group)
        stats["paid_without"] += int(easy.sum())
    if ready:
        for j, s in zip(ready, p.bank.views([p.ids[j] for j in ready]), strict=True):
            v = json.loads(s)
            assert (
                v["phase"] == "selecting_hand" and v["current_round"]["hands_left"] == 1
            )
            if v["blind"]["key"] == "bl_hook" or any(
                x["face_down"] for x in v["hand"] + v["jokers"]
            ):
                continue
            assert len(v["hand"]) <= 10
            d = R.forecast(p, j, v, stats)
            # Never pay or trade if the original intended exactly this setup.
            d["previews"] = {
                k: y
                for k, y in d["previews"].items()
                if y["commands"][0] != cmd[j].tolist()
            }
            if d["previews"]:
                d["old"] = cmd[j].tolist()
                d["draws"] = v["current_round"]["discards_left"]
                plan[j] = d
    return plan
