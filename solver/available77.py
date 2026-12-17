"""Reproducible public screen for an immediate finishing play, without a
look into a live copy. The Hook may change held cards before scoring, so
its unsampled projection is not used. Preserve the full public card order.
"""

import json
from collections import Counter, defaultdict

import numpy as np


def available(p, cmd, stats):
    import grid16
    from late_hands_u35 import visible

    ids = np.flatnonzero(np.isin(cmd[:, 0], [0, 1]))
    if not len(ids):
        return {}
    stats["all"] += len(ids)
    sizes, dark = visible(p, ids)
    mask = (sizes > 0) & (sizes <= 10) & ~dark
    act = cmd[ids, 0]
    play = np.flatnonzero((act == 0) & mask)
    if len(play):
        values, good = p.preview(cmd, ids[play])
        ok = good[:, -1] & (values[:, -1, 0] > 0.5) & (values[:, -1, 6] < 0.5)
        mask[play[~ok | (values[:, -1, 5] > 0.5)]] = False
    possible = defaultdict(list)
    result = {}
    for j in np.flatnonzero(mask):
        i = int(ids[j])
        if p.legal[i, 0]:
            possible[int(sizes[j])].append(i)
    for size, group in possible.items():
        moves = grid16.subsets(size)
        values, legal = grid16.grid(p.bank, p.shape, [p.ids[i] for i in group], moves)
        stats["tested"] += len(group)
        stats["score"] += len(legal)
        ok = legal & (values[:, 0] == 1) & (values[:, 5] > 0.5) & (values[:, 6] < 0.5)
        score = np.where(ok, values[:, 1], -np.inf).reshape(len(group), len(moves))
        best = score.argmax(1)
        active = np.flatnonzero(np.isfinite(score.max(1)))
        if not len(active):
            continue
        views = p.bank.views([p.ids[group[j]] for j in active])
        for j, x in zip(active, views, strict=True):
            v = json.loads(x)
            i = group[j]
            assert v["phase"] == "selecting_hand" and len(v["hand"]) == size
            if v["blind"]["key"] == "bl_hook" or any(
                b["face_down"] for b in v["jokers"] + v["hand"]
            ):
                stats["excluded"] += 1
                continue
            cand = moves[best[j]]
            if cmd[i].tolist() == cand:
                stats["equal"] += 1
                continue
            result[i] = dict(
                move=cand,
                score=float(values[j * len(moves) + best[j], 4]),
                options=int(ok.reshape(len(group), -1)[j].sum()),
                before=cmd[i].tolist(),
                hands=int(v["current_round"]["hands_left"]),
                discards=int(v["current_round"]["discards_left"]),
                ante=v["game"]["ante"],
                blind=v["blind"]["key"],
            )
    stats["options"] += len(result)
    return result
