"""Compare both one-command interventions and a different continuation strategy
on the same sampled public future. The real seat is never an input to roll()."""

import futures16 as sim
import numpy as np
import torch
from strategy16 import continue_holding


@torch.inference_mode()
def roll(net, decoder, root, mem, alternatives, phase, n, spec, counter):
    from blocked_pack import Guard
    from positions import Packed

    ix = list(alternatives)
    worlds, ok, keys = sim.fork(root, ix, phase, n)
    counter["projection_diff"] += int((~ok).sum())
    cmd = []
    option = []
    seats = []
    idx = []
    slices = {}
    for j, i in enumerate(ix):
        if not ok[j]:
            continue
        start = len(cmd)
        for t in range(n):
            for a, b in alternatives[i]:
                seats.append(j * n + t)
                idx.append(i)
                cmd.append(a)
                option.append(b)
        slices[i] = (keys[j], slice(start, len(cmd)))
    if not seats:
        return {}
    bank = Guard(worlds.copy(seats))
    q = np.asarray(cmd, np.int32)
    ctx = mem[idx]
    mode = np.asarray(option, bool)
    size = len(q)
    active = np.arange(size)
    settled = np.zeros(size, bool)
    clear = np.zeros(size, np.int8)
    pred = np.zeros(size, float)
    counter["futures"] += size
    for step in range(40):
        if not len(active):
            break
        status = np.array(bank.step(active.tolist(), q.tolist()))
        win = status[:, 3].astype(bool)
        end = win | status[:, 4].astype(bool)
        passed = win | (status[:, 0] == 2)
        clear[active[passed]] = 1
        pred[active[win]] = 1.0
        read = passed & ~end
        if read.any():
            pred[active[read]] = sim.value(net, bank, active[read].tolist(), ctx[read])
        counter["steps"] += len(active)
        done = passed | end
        settled[active[done]] = True
        active = active[~done]
        if not len(active):
            break
        p = Packed(bank, active)
        q, ctx = decoder(net, p, ctx[~done])
        counter["cover"] += sim.preview_patch(p, q)
        use = np.flatnonzero(mode[active])
        if len(use):
            continue_holding(p, q, use, spec, counter)
    assert np.isfinite(pred).all() and not bank.locked
    counter["truncated"] += int((~settled).sum())
    results = {}
    for i, (key, sl) in slices.items():
        valid = settled[sl].reshape(n, -1).all(0)
        if not valid[0]:
            continue
        c = clear[sl].reshape(n, -1)
        v = pred[sl].reshape(n, -1)
        gap = v - v[:, [0]]
        change = c - c[:, [0]]
        results[i] = dict(
            key=key,
            valid=valid,
            wins=c.sum(0),
            value=v.mean(0),
            sigma=gap.std(0),
            gains=(change > 0).sum(0),
            losses=(change < 0).sum(0),
            count=n,
        )
    return results


def grouped(net, decoder, root, mem, plans, phase, n, spec, counter):
    result = {}
    piece = {}
    total = 0
    for i, a in plans.items():
        size = n * len(a)
        if piece and total + size > 720:
            result.update(roll(net, decoder, root, mem, piece, phase, n, spec, counter))
            piece = {}
            total = 0
        piece[i] = a
        total += size
    if piece:
        result.update(roll(net, decoder, root, mem, piece, phase, n, spec, counter))
    return result
