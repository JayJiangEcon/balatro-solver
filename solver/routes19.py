"""Paired shop branches through one or more played blinds.
Only the visible packet is used for reconstruction. A single mandate can
cover a sale and its immediate purchase, or a conditional extra reroll.
"""

import json
from collections import Counter

import futures16 as F
import numpy as np
import torch
from front import stop
from replace16 import listing, purchasable
from terminal_shop17 import visible_key

NEXT_ROLL = -2
NONE = -1


def kind(pair):
    a, target = pair
    if target >= 0:
        return "replace"
    if target == NEXT_ROLL:
        return "look_again"
    return {5: "roll", 6: "leave", 8: "buy", 12: "voucher", 13: "pack", 22: "use"}[a[0]]


def key(v, target):
    return visible_key(v, target) if target >= 0 else None


def menu(p, rows, bound):
    # The last-shop protocol is kept separate. Ante rewinds are normal here.
    all_options = listing(p, list(rows), bound - 1)
    result = {}
    for i, options in all_options.items():
        assert options[0] == ([6] + [-1] * 6, NONE)
        v = rows[i]
        fee = int(round(10 * p.f[i, 21]))
        if (
            p.legal[i, 5]
            and v["game"]["dollars"] - v["game"]["bankrupt_at"] >= max(1, fee) * 2 + 5
        ):
            options.append(([5] + [-1] * 6, NEXT_ROLL))
        if len(options) > 1:
            result[i] = options
    return result


def execute_follow(p, i, target, signature, action):
    if target >= 0:
        if not purchasable(p, i, target):
            return "cancel"
        if signature is not None:
            v = json.loads(p.bank.views([p.ids[i]])[0])
            if key(v, target) != signature:
                return "cancel"
        action[:] = [8, target] + [-1] * 5
        return "purchase"
    if target == NEXT_ROLL:
        if int(action[0]) == 6 and p.legal[i, 5]:
            action[:] = [5] + [-1] * 6
            return "rerolled"
        return "kept"
    raise ValueError("invalid second step")


@torch.inference_mode()
def simulate(net, dec, worlds, acts, memory, follow, limit, stats, budget):
    from blocked_pack import Guard
    from positions import Packed

    n = len(acts)
    player = Guard(worlds)
    cmd = acts.copy()
    ctx = memory
    assert len(memory) == n and 1 <= limit <= 3
    level = np.zeros(n, np.int8)
    done = np.zeros(n, bool)
    paid = np.zeros(n, bool)
    value = np.zeros(n, np.float32)
    success = np.zeros(n, bool)
    valid = np.ones(n, bool)
    valid[follow >= 0] = False
    double = np.zeros(n, bool)
    ids = np.arange(n)
    for tick in range(budget):
        if not len(ids):
            break
        if not tick % 16:
            stop()
        if tick == 40 * limit:
            stats["longer"] += len(ids)
        if tick >= 40 * limit:
            stats["continued_steps"] += len(ids)
        stats["steps"] += len(ids)
        status = player.step(ids.tolist(), cmd.tolist())
        wins = np.fromiter((bool(s[3]) for s in status), bool, len(ids))
        term = np.fromiter((bool(s[4]) for s in status), bool, len(ids)) | wins
        cashout = np.fromiter((s[0] == 2 for s in status), bool, len(ids))
        # A cash-out menu is counted once, even if the actor moves a joker.
        cleared = cashout & ~paid[ids]
        paid[ids] = cashout
        level[ids[cleared]] += 1
        assert level.max() <= limit
        terminal = (level[ids] == limit) | term
        success[ids[terminal]] = wins[terminal] | (cleared[terminal] & ~term[terminal])
        done[ids[terminal]] = True
        value[ids[wins]] = 1.0
        leaf = terminal & ~term
        if leaf.any():
            value[ids[leaf]] = F.value(net, player, ids[leaf].tolist(), ctx[leaf])
        live = ~terminal
        ids = ids[live]
        if not len(ids) or tick + 1 >= budget:
            break
        state = Packed(player, ids)
        cmd, ctx = dec(net, state, ctx[live])
        if tick == 0:
            for r in np.flatnonzero(follow[ids] != NONE):
                lane = ids[r]
                target = follow[lane]
                # Removing our joker leaves the current shop shelf in place.
                status = execute_follow(state, r, target, None, cmd[r])
                if status == "purchase":
                    valid[lane] = True
                if status == "rerolled":
                    double[lane] = True
                stats["then/" + status] += 1
        stats["assists"] += F.preview_patch(state, cmd)
    stats["truncated"] += int((~done).sum())
    if player.locked:
        valid[player.locked] = False
        stats["locked"] += len(player.locked)
    assert np.all(np.isfinite(value)) and np.min(value) >= 0 and np.max(value) <= 1
    reached = np.minimum(level.astype(int), limit)
    reached[(value == 1) & success] = limit
    return dict(
        valid=done & valid,
        clear=success,
        first=(reached >= 1) | success,
        prob=value,
        double=double,
    )


def compare(net, dec, p, mem, plans, count, phase, limit, stats):
    rows = list(plans)
    if not rows:
        return {}
    worlds, ok, keys = F.fork(p, rows, phase, count)
    stats["projection_diff"] += int((~ok).sum())
    ids = np.flatnonzero(ok)
    if not len(ids):
        return {}
    order = []
    args = []
    follow = []
    contexts = []
    parts = {}
    for r in ids:
        i = rows[r]
        start = len(order)
        for t in range(count):
            for a, b in plans[i]:
                order.append(r * count + t)
                args.append(a)
                follow.append(b)
                contexts.append(i)
        parts[i] = slice(start, len(order))
    stats["branches"] += len(order)
    engine = worlds.copy(order)
    path = simulate(
        net,
        dec,
        engine,
        np.asarray(args, np.int32),
        mem[contexts],
        np.array(follow, int),
        limit,
        stats,
        160 * limit,
    )
    result = {}
    for r in ids:
        i = rows[r]
        sl = parts[i]
        w = len(plans[i])
        rx = {k: v[sl].reshape(count, w) for k, v in path.items()}
        v = rx["prob"].astype(float)
        valid = rx["valid"].all(0)
        if not valid[0]:
            continue
        won = rx["clear"]
        gains = won & ~won[:, :1]
        losses = ~won & won[:, :1]
        result[i] = dict(
            key=keys[r],
            count=count,
            depth=limit,
            valid=valid,
            gains=gains.sum(0),
            losses=losses.sum(0),
            passes=won.sum(0),
            first=rx["first"].sum(0),
            mean=v.mean(0),
            sd=(v - v[:, :1]).std(0, ddof=1),
            double=rx["double"].sum(0),
        )
    return result


def batch(net, dec, p, mem, plans, count, phase, limit, stats, cap=512):
    entries = {}
    size = 0
    out = {}
    for i, items in plans.items():
        if entries and size + count * len(items) > cap:
            out.update(compare(net, dec, p, mem, entries, count, phase, limit, stats))
            size = 0
            entries = {}
        entries[i] = items
        size += len(items) * count
    if entries:
        out.update(compare(net, dec, p, mem, entries, count, phase, limit, stats))
    return out
