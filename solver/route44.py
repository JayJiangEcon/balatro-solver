"""Test a sequence of free swaps and a hand, then play to the next shop.
Every physical command advances the actor's public memory. Only outcome
or shop-state win probability is used for selection. Profiling quantities
and nomination priorities cannot enter the final choice."""

import json
import math
import time
from collections import Counter

import futures16 as F
import numpy as np
import torch
from front import stop


def validate(p, row, act):
    typ, obj, *tail = act
    assert p.legal[row, typ]
    if typ == 15:
        assert p.objects[row, 15, p.h + obj] and obj >= 1 and all(t < 0 for t in tail)
    else:
        assert typ in (0, 1) and obj == -1
        selected = [i for i in tail if i >= 0]
        assert 0 < len(selected) <= 5 and selected == sorted(set(selected))
        assert selected + [-1] * (5 - len(selected)) == tail
        assert max(selected) < int(p.f[row, sum(p.w[:6])])


def extend(net, dec, base, plans, initial, stats, track):
    from blocked_pack import Guard
    from positions import Packed

    n = len(plans)
    assert len(initial) == n > 0 and all(1 <= len(x) <= 4 for x in plans)
    last = np.array([len(x) - 1 for x in plans])
    acting = np.arange(n)
    value = np.zeros(n, float)
    won = np.zeros(n, bool)
    ended = np.zeros(n, bool)
    passed = np.zeros(n, bool)
    released = np.zeros(n, bool)
    observed = np.zeros(n, bool)
    command = np.array([s[0] for s in plans], np.int32)
    context = initial
    bank = Guard(base)
    if track:
        trace = [[] for _ in acting]
    for t in range(80):
        if not len(acting):
            break
        if not t % 12:
            stop()
        assert len(command) == len(acting) == len(context)
        a = command.tolist()
        if track:
            for i, c in zip(acting, a, strict=True):
                trace[i].append(c)
        status = np.asarray(bank.step(acting.tolist(), a))
        stats["steps"] += len(acting)
        assert (status[:, 5] <= 3).all()
        over = status[:, 4].astype(bool)
        wins = status[:, 3].astype(bool)
        assert not (wins & ~over).any()
        cash = (status[:, 0] == 2) & ~over
        passed[acting[cash | wins]] = True
        arrived = (status[:, 0] == 3) & ~over
        assert passed[acting[arrived]].all()
        done = over | arrived
        assert not (done & (last[acting] > t)).any()
        settled = acting[arrived]
        if len(settled):
            value[settled] = F.value(net, bank, settled.tolist(), context[arrived])
            released[settled] = True
            if track:
                assert all(
                    json.loads(x)["phase"] == "shop"
                    for x in bank.views(settled.tolist())
                )
        value[acting[wins]] = 1
        won[acting[wins]] = True
        ended[acting[done]] = True
        acting = acting[~done]
        if not len(acting):
            break
        p = Packed(bank, acting)
        command, context = dec(net, p, context[~done])
        forced = np.flatnonzero(last[acting] > t)
        if not len(forced) or len(forced) != len(acting):
            stats["terminal_play"] += F.preview_patch(p, command)
        for j in forced:
            move = plans[acting[j]][t + 1]
            if track:
                validate(p, j, move)
            command[j] = move
        stats["prescribed"] += len(forced)
        observed[acting[forced]] = True
    stats["locked"] += len(bank.locked)
    stats["interrupted"] += int((~ended).sum())
    assert not bank.locked and ended.all()
    assert np.array_equal(released | won, passed) and np.array_equal(observed, last > 0)
    assert (
        np.isfinite(value).all()
        and (value >= 0.0).all()
        and (value <= 1.0).all()
        and (value[~passed] == 0.0).all()
    )
    stats["resolved"] += n
    if track:
        for path, route in zip(trace, plans, strict=True):
            assert path[: len(route)] == route
        sig = bank.hashes(list(range(n)))
    return value, passed, won, (trace if track else None), (sig if track else None)


@torch.inference_mode()
def block(net, dec, p, mem, menus, phase, size, counts, track=False, reverse=False):
    rows = list(menus)
    assert 0 < len(rows) and all(2 <= len(menus[i]) <= 9 for i in rows)
    world, ok, keys = F.fork(p, rows, phase, size)
    counts["projection_diff"] += int((~ok).sum())
    assert ok.all()
    plans = []
    where = []
    contexts = []
    at = {}
    for lane, i in enumerate(rows):
        group = menus[i][::-1] if reverse else menus[i]
        first = len(plans)
        plans.extend(group * size)
        contexts.extend([i] * (len(group) * size))
        where.extend((lane * size + np.arange(size)).repeat(len(group)).tolist())
        at[i] = (slice(first, len(plans)), keys[lane])
    b = world.copy(where)
    n = len(plans)
    counts["simulated"] += n
    if track:
        backup = b.copy(list(range(n)))
        sig = b.hashes(list(range(n)))
        for i, (sl, k) in at.items():
            width = len(menus[i])
            ids = sig[sl]
            assert len(set(ids)) == size
            assert all(
                len(set(ids[j : j + width])) == 1 for j in range(0, len(ids), width)
            )
    value, passed, gold, trace, final = extend(
        net, dec, b, plans, mem[contexts], counts, track
    )
    if track:
        out = backup.replay(trace)
        assert backup.hashes(list(range(n))) == final
        assert [s[3] for s in out] == gold.tolist() and [
            s[0] == 3 or s[3] for s in out
        ] == passed.tolist()
        counts["replayed"] += n
    response = {}
    for i, (sl, key) in at.items():
        v = value[sl].reshape(size, -1)
        s = passed[sl].reshape(size, -1).astype(np.int8)
        if reverse:
            v = v[:, ::-1]
            s = s[:, ::-1]
        uplift = v - v[:, :1]
        gap = s - s[:, :1]
        response[i] = dict(
            key=key,
            n=size,
            value=v.mean(0),
            passes=s.sum(0),
            gain=(gap > 0).sum(0),
            loss=(gap < 0).sum(0),
            noise=uplift.std(0, ddof=1),
            up=(uplift > 0.001).sum(0),
            down=(uplift < -0.001).sum(0),
        )
    return response


def measure(
    net, dec, p, mem, options, phase, size, counters, track=False, reverse=False
):
    queue = {}
    answer = {}
    n = 0
    for i, g in options.items():
        if n + size * len(g) > 640:
            answer.update(
                block(net, dec, p, mem, queue, phase, size, counters, track, reverse)
            )
            queue = {}
            n = 0
        n += size * len(g)
        queue[i] = g
    if queue:
        answer.update(
            block(net, dec, p, mem, queue, phase, size, counters, track, reverse)
        )
    return answer


def confidence(row):
    val = np.array(row["value"])
    std = np.array(row["noise"])
    swing = np.array(row["gain"]) - np.array(row["loss"])
    assert np.allclose(swing, np.array(row["passes"]) - row["passes"][0])
    return val - val[0], std / math.sqrt(row["n"]), swing


def finalists(row, options):
    d, se, g = confidence(row)
    good = (d >= 0.003) & (g >= 0)
    priority = d - 0.15 * se
    keep = [0]
    perm = np.array([len(q["plan"]) > 1 for q in options], bool)
    for mask in (~perm, perm):
        pick = good & mask & (priority > 0)
        if pick.any():
            keep.append(int(np.where(pick, priority, -np.inf).argmax()))
    return keep


def accept(row, policy):
    d, se, g = confidence(row)
    floor = policy.minimum
    rank = d - policy.uncertainty * se
    eligible = (rank >= floor) & (g >= 0)
    if not eligible.any():
        return 0
    return int(np.where(eligible, rank, -np.inf).argmax())


def evaluate(net, dec, p, mem, proposals, spec, stats, *, track=False):
    start = time.perf_counter()
    plans = {i: [s["plan"] for s in group] for i, group in proposals.items()}
    screen = measure(net, dec, p, mem, plans, "PLAY44A", spec.screen, stats, track)
    check = {}
    log = {}
    out = {}
    for i, r in screen.items():
        selected = finalists(r, proposals[i])
        log[i] = dict(
            labels=[u["kind"] for u in proposals[i]],
            menu=plans[i],
            stage=r,
            kept=selected,
            which=0,
        )
        if len(selected) > 1:
            check[i] = [plans[i][k] for k in selected]
    proof = measure(net, dec, p, mem, check, "PLAY44B", spec.confirm, stats, track)
    stats["second_opinion"] += len(proof)
    for i, q in proof.items():
        assert screen[i]["key"] == q["key"]
        j = accept(q, spec)
        k = log[i]["kept"][j]
        log[i].update(proof=q, which=k)
        if not k:
            continue
        out[i] = plans[i][k]
        log[i].update(nomination=[proposals[i][j]["proposal"] for j in (0, k)])
        stats["selected"] += 1
        stats["selected_layout"] += len(out[i]) > 1
        stats["same_clear_count"] += q["gain"][j] == q["loss"][j]
        stats["both_certain"] += q["passes"][0] == q["passes"][j] == q["n"]
    stats["continuation_wall"] += time.perf_counter() - start
    return out, log
