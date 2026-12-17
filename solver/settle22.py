"""Recheck only selected finishing moves in fresh coupled worlds.
The heavy first-pass low-roll screen is never given an active game object.
Only the current public belief and visible cash-out totals are used here."""

import json

import futures16 as F
import income22 as I
import numpy as np
import torch


def propose(p, cmd, stats, min_gain):
    rows = I.eligible(p, cmd)
    if not rows:
        return {}, {}
    stats["eligible"] += len(rows)
    tabs = I.outputs(p, cmd, rows, stats)
    menus = {}
    records = {}
    for i, tab in tabs.items():
        picks = I.choose(tab, min_gain)
        if not picks:
            continue
        menu = I.moves(p, i, tab, picks)
        assert menu[0] == cmd[i].tolist()
        menus[i] = menu
        records[i] = dict(menu=menu, projected=tab[picks], candidate_count=len(tab))
    stats["possible"] += len(menus)
    return menus, records


def readout(view):
    v = json.loads(view)
    if v["phase"] != "round_eval":
        raise ValueError("not at the cash-out screen")
    return (
        v["game"]["dollars"] + v["current_round"]["cash_out"],
        len(v["consumables"]),
        len(v["jokers"]),
        len(v["deck"]),
        sum(x["level"] for x in v["hands"].values()),
    )


@torch.inference_mode()
def confirm(net, p, mem, menus, count, stats, reverse=False):
    if not menus:
        return {}
    from blocked_pack import Guard

    rows = list(menus)
    worlds, valid, keys = F.fork(p, rows, "ENDRESOURCES22", count)
    stats["projection_diff"] += int((~valid).sum())
    ids = []
    commands = []
    which = []
    slices = {}
    for j, i in enumerate(rows):
        if not valid[j]:
            continue
        start = len(ids)
        for test in range(count):
            for move in menus[i][::-1] if reverse else menus[i]:
                ids.append(j * count + test)
                commands.append(move)
                which.append(i)
        slices[i] = (keys[j], slice(start, len(ids)))
    if not ids:
        return {}
    bank = Guard(worlds.copy(ids))
    lanes = list(range(len(ids)))
    results = bank.step(lanes, commands)
    assert not bank.locked
    ok = np.array([x[0] == 2 and not x[3] and not x[4] for x in results])
    permitted = np.flatnonzero(ok)
    stats["samples"] += len(ids)
    stats["noncash"] += int((~ok).sum())
    resources = np.zeros((len(ids), 5))
    values = np.zeros(len(ids))
    if len(permitted):
        resources[permitted] = np.array(
            [readout(x) for x in bank.views(permitted.tolist())], float
        )
        values[permitted] = F.value(
            net, bank, permitted.tolist(), mem[np.array(which)[permitted]]
        )
    assert np.isfinite(resources).all() and np.isfinite(values).all()
    out = {}
    for i, (key, sl) in slices.items():
        if not ok[sl].all():
            stats["unstable"] += 1
            continue
        r = resources[sl].reshape(count, -1, 5)
        q = values[sl].reshape(count, -1)
        if reverse:
            r = r[:, ::-1]
            q = q[:, ::-1]
        diff = r - r[:, :1]
        out[i] = dict(
            key=key,
            n=count,
            worst=diff.min(0),
            mean=diff.mean(0),
            value=q.mean(0),
            spread=(q - q[:, :1]).std(0, ddof=1),
        )
    return out


def select(tab, result, spec):
    diff, ok, potential = I.margins(tab)
    assert ok.all() and (potential[1:] >= spec.min_gain).all()
    delta = result["value"] - result["value"][0]
    spread = result["spread"] / np.sqrt(result["n"])
    mean = result["mean"]
    worst = result["worst"]
    plain = (worst >= -1.0e-7).all(1)
    matched = (
        (mean[:, 0] >= diff[:, 3] - 0.01)
        & (mean[:, 1] >= diff[:, 4] - 0.01)
        & (mean[:, 4] >= diff[:, 13] - 0.01)
    )
    # If value estimates differ substantially from physical measurements, retain
    # the original choice. No compare can overrule a projected failed clear.
    allow = (
        plain
        & matched
        & (delta >= -spec.guard)
        & (delta + 0.005 * potential >= -spec.tolerance)
    )
    rank = 0.005 * potential + delta - 0.30 * spread
    use = allow & (rank > 0)
    return int(np.argmax(np.where(use, rank, -np.inf))) if use.any() else 0
