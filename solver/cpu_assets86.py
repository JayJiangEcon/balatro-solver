import json
from collections import Counter, defaultdict
from itertools import combinations

import cpu_sweep84 as R
import futures16 as F
import numpy as np
import targets19 as U
import tarot19 as T

PLANETS = set(
    "c_mercury c_pluto c_venus c_earth c_mars c_jupiter c_saturn c_uranus c_neptune c_planet_x c_ceres c_eris".split()
)
ECON = {"c_hermit", "c_temperance"}


def actions(p, j, v):
    # Slot refers to the local row displayed to the actor. Only queries of
    # the pointer prefix table need the corresponding flattened entity.
    for op, zone, label, where in (
        (9, "jokers", "sell_joker", p.h),
        (10, "consumables", "sell_item", sum(p.shape[:2])),
    ):
        if not p.legal[j, op]:
            continue
        for k, c in enumerate(v[zone]):
            if (
                not p.objects[j, op, where + k]
                or c.get("face_down")
                or not c.get("key")
            ):
                continue
            yield label, c["key"], [op, k, -1, -1, -1, -1, -1]
    for k, c in enumerate(v["consumables"]):
        if c.get("face_down") or not T.legal(p, j, 11, k):
            continue
        key = c["key"]
        if key in PLANETS | ECON:
            yield (
                ("planet" if key in PLANETS else "money"),
                key,
                [11, k, -1, -1, -1, -1, -1],
            )
        if key not in T.LIMIT:
            continue
        n = len(v["hand"])
        opts = [
            [11, k, *a, *[-1] * (5 - r)]
            for r in range(2 if key == "c_death" else 1, min(n, T.LIMIT[key]) + 1)
            for a in combinations(range(n), r)
        ]
        mask = U.valid(p, j, opts)
        for b, ok in zip(opts, mask, strict=True):
            if ok:
                yield "target", key, b


def forecast(p, j, v, stats):
    import grid16

    n = len(v["hand"])
    plays = R.cards(n)
    options = list(actions(p, j, v))
    tags = Counter(t for t, k, a in options)
    record = dict(
        boss=v["blind"]["key"],
        ante=v["game"]["ante"],
        hands=v["current_round"]["hands_left"],
        need=max(v["blind"]["chips"] - v["game"]["chips"], 1),
        menu=tags,
        previews={},
        n=n,
    )
    if not options:
        return record
    bank, mask, keys = F.fork(p, [j], "HELD86", 2)
    assert mask.all()
    record["key"] = keys[0]
    cap = min(96, max(1, 90000 // len(plays)))
    best = {}
    moves = record["previews"]
    stats["eligible"] += 1
    for z in range(0, len(options), cap):
        batch = options[z : z + cap]
        ids = list(range(2 * len(batch)))
        probe = bank.copy([0, 1] * len(batch))
        score = probe.step(ids, [a for _, _, a in batch for c in (0, 1)])
        stats["pairs"] += len(batch)
        screens = probe.views(ids)
        permitted = []
        for r, (group, key, a) in enumerate(batch):
            slots = [r * 2, r * 2 + 1]
            if any(score[x][0] != 1 or score[x][4] for x in slots):
                stats["left"] += 1
                continue
            safe = True
            for x in slots:
                w = json.loads(screens[x])
                if len(w["hand"]) != n or any(
                    t["face_down"] for t in w["hand"] + w["jokers"]
                ):
                    safe = False
            if not safe:
                stats["other"] += 1
                continue
            permitted.append(r)
        if not permitted:
            continue
        rows = [i * 2 + x for i in permitted for x in (0, 1)]
        shp, _, _ = probe.observe(rows)
        assert shp[0] == n
        a, b = grid16.grid(probe, shp, rows, plays)
        allowed = b & (a[:, 0] == 1) & (a[:, 6] < 0.5)
        v0 = np.where(allowed & (a[:, 5] > 0.5), a[:, 1], -np.inf).reshape(
            len(permitted), 2, len(plays)
        )
        vmin = v0.min(axis=1)
        stats["available"] += len(permitted)
        stats["legal"] += int(b.sum())
        stats["checked_options"] += int(allowed.sum())
        stats["low_agreement"] += int(
            (np.isfinite(v0[:, 0]) != np.isfinite(v0[:, 1])).sum()
        )
        for t, r in enumerate(permitted):
            group, key, cmd = batch[r]
            ix = int(vmin[t].argmax())
            metric = float(vmin[t, ix])
            if metric <= best.get(group, -np.inf):
                continue
            assert np.isfinite(metric)
            best[group] = metric
            moves[group] = dict(
                asset=key, commands=[cmd, plays[ix]], public_score=metric
            )
    return record
