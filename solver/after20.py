"""One-step public-future value estimates for a ragged menu of legal plays.
An environment projection is checked for identity at the decision time.
Each draw order is shared by all alternative actions within that decision.
No assumption that the next hand or its score is visible in advance.
"""

import battle16 as fight
import futures16 as F
import numpy as np
import plays16 as draw
import torch


def index_of_move(a):
    return sum(1 << int(v) for v in a[2:] if v >= 0)


def shortlist(p, i, cmd, tab, width):
    # Include the existing tactical proposals, then actions near the network
    # subset that change particular cards without replacing the whole plan.
    size = draw.number(p, i)
    menu, meta = fight.proposals(p, i, cmd, tab, min(9, width))
    if "reason" in meta or len(menu) < 2:
        return [cmd.tolist()], ["baseline"]
    masks = tab[:, 0].astype(int)
    original = index_of_move(cmd)
    prior = int(np.flatnonzero(masks == original)[0])
    distance = np.array([(original ^ int(t)).bit_count() for t in masks])
    count = tab[:, 5]
    ratio = np.where(tab[:, 4] > 0.5, 0.0, np.minimum(1.0, tab[:, 2] / tab[:, 3]))

    def normalize(x):
        return (x - x.min()) / max(1.0e-6, float(np.ptp(x)))

    potential = normalize(tab[:, 8]) + normalize(tab[:, 9])
    value = normalize(ratio) + 0.24 * potential
    labels = list(meta["labels"])

    def add(ix, kind, score, tag):
        if len(menu) >= width or not p.legal[i, kind] or not ix.any():
            return
        for t in np.argsort(-np.where(ix, score, -np.inf), kind="stable"):
            if not ix[t]:
                break
            proposal = draw.play(tab, size, int(t), kind)
            if proposal not in menu:
                menu.append(proposal)
                labels.append(tag)
                return

    same = count == count[prior]
    other = (distance == 2) & same
    adjacent = distance == 1
    preferred = int(cmd[0])
    root_score = potential if preferred else value
    add(other, preferred, root_score, "one_replacement")
    add(adjacent, preferred, root_score, "size_change")
    add(other, 1, quota(potential, masks, original), "hold_other")
    # Explicitly cover a different poker family and a second family. A
    # proposal need not use the highest-level family to be worth evaluating.
    known = tab[:, 1].astype(int)
    tried = {known[prior]}

    def called():
        return {
            int(known[int(np.flatnonzero(masks == index_of_move(a))[0])])
            for a in menu
            if a[0] == 0
        }

    for _ in range(2):
        target = ~np.isin(known, list(called() | tried)) & (ratio > 0.0)
        add(target, 0, value, "new_family")
    add(distance > 0, 0, ratio * 0.97 + normalize(tab[:, 7]) * 0.03, "other_score")
    add(count >= 4, 1, potential, "large_redraw")
    assert len(menu) == len(labels) == len({tuple(x) for x in menu})
    return menu, labels


def quota(potential, masks, original):
    return potential - 0.01 * np.array([(original ^ int(x)).bit_count() for x in masks])


@torch.inference_mode()
def estimate(net, p, mem, menus, phase, count, stats):
    from blocked_pack import Guard

    rows = list(menus)
    if not rows:
        return {}
    worlds, ok, keys = F.fork(p, rows, phase, count)
    stats["projection_diff"] += int((~ok).sum())
    ids = []
    moves = []
    lanes = []
    parts = {}
    for j, i in enumerate(rows):
        if not ok[j]:
            continue
        start = len(ids)
        for r in range(count):
            for act in menus[i]:
                ids.append(j * count + r)
                moves.append(act)
                lanes.append(i)
        parts[i] = (keys[j], slice(start, len(ids)))
    if not ids:
        return {}
    bank = Guard(worlds.copy(ids))
    state = bank.step(list(range(len(ids))), moves)
    assert not bank.locked
    status = np.asarray(state)
    win = status[:, 3].astype(bool)
    done = status[:, 4].astype(bool) | win
    val = win.astype(np.float64)
    dead = done & ~win
    covered = (status[:, 0] == 2) | win
    live = np.flatnonzero(~done)
    if len(live):
        val[live] = F.value(net, bank, live.tolist(), mem[np.array(lanes)[live]])
    stats["steps"] += len(moves)
    stats["terminal"] += int(done.sum())
    assert np.isfinite(val).all() and (val >= 0).all() and (val <= 1).all()
    out = {}
    for i, (key, sl) in parts.items():
        v = val[sl].reshape(count, -1)
        rel = v - v[:, :1]
        out[i] = dict(
            key=key,
            count=count,
            value=v.mean(0),
            sigma=rel.std(axis=0, ddof=1),
            dead=dead[sl].reshape(count, -1).sum(0),
            covers=covered[sl].reshape(count, -1).sum(0),
        )
    return out


def group(net, p, mem, menus, phase, count, stats, limit=640):
    pending = {}
    n = 0
    results = {}
    for i, sub in menus.items():
        size = len(sub) * count
        if pending and n + size > limit:
            results.update(estimate(net, p, mem, pending, phase, count, stats))
            pending = {}
            n = 0
        pending[i] = sub
        n += size
    if pending:
        results.update(estimate(net, p, mem, pending, phase, count, stats))
    return results
