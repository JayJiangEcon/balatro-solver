"""Shortlist tactical actions by both immediate scoring and public draw utility.
A hold estimate is never sufficient to change a move. Independent, paired full-blind
continuations evaluate the original neural move and all shortlisted alternatives."""

import sys
from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from front import HERE, sha
from plays16 import DRAWLIB, features, library, number, play, tables
from risk16 import Judge, model_path

RISK = "fc073a37740c76df6a78b7be37f4970487bffccdd318a0b8c6355ec84b676511"


def proposals(p, i, cmd, tab, limit):
    n = number(p, i)
    play_ok = bool(p.legal[i, 0])
    discard_ok = bool(p.legal[i, 1])
    current = cmd.tolist()
    bits = sum(1 << int(j) for j in current[2:] if j >= 0)
    original = np.flatnonzero(tab[:, 0] == bits)
    if len(original) != 1:
        return [current], {"reason": "ambiguous"}
    org = int(original[0])
    lv, price, delta, types, upside, log_value, reward = features(p, i, tab)
    if current[0] == 0 and delta[org] >= 1 and not tab[org, 4]:
        return [current], {"reason": "covered"}
    moves = [current]
    tags = ["baseline"]
    meta = []

    def add(kind, index, label):
        if (
            len(moves) >= limit
            or (kind == 0 and not play_ok)
            or (kind == 1 and not discard_ok)
        ):
            return
        a = play(tab, n, int(index), kind)
        if a in moves:
            return
        moves.append(a)
        tags.append(label)

    def scale(v):
        return (v - v.min()) / max(float(v.max() - v.min()), 1.0e-6)

    left = int(round(p.f[i, 13] * 10))
    score = np.where(tab[:, 4] > 0.5, 0.0, delta)
    playable = score.clip(0.0, 1.0)
    robust = scale(log_value)
    greedy = scale(upside)
    now = scale(playable)
    reserve = 0.46 * robust + 0.54 * greedy
    scarce = scale(reward)
    best = int(score.argmax())
    add(0, best, "score")
    add(1, int(upside.argmax()), "potential")
    if np.ptp(reward) > 1e-5:
        add(1, int((scarce + 0.08 * reserve).argmax()), "upgraded")
    if left >= 2:
        add(0, int((now + 0.46 * reserve).argmax()), "sustain")
        add(0, int((0.33 * now + reserve).argmax()), "develop")
    add(1, int(log_value.argmax()), "typical")
    if left >= 2:
        add(0, int((0.25 * now + 0.45 * reserve + 0.55 * scarce).argmax()), "combine")
    add(1, int((0.75 * greedy + 0.25 * scale(tab[:, 11])).argmax()), "peak")
    if left >= 2:
        add(0, int(upside.argmax()), "retain")
    add(1, org, "discard_instead")
    if left >= 2:
        add(0, org, "play_instead")
    # Cover different hand memberships even when most objectives liked the same set.
    if len(moves) < limit:
        for t in range(n):
            switched = np.flatnonzero((tab[:, 0].astype(int) ^ bits) & (1 << t))
            if len(switched):
                if discard_ok:
                    add(1, switched[int(reserve[switched].argmax())], "redraw_other")
                if left >= 2:
                    add(
                        0,
                        switched[int((now + 0.2 * reserve)[switched].argmax())],
                        "play_other",
                    )
            if len(moves) >= limit:
                break
    for a in moves:
        j = int(
            np.flatnonzero(tab[:, 0] == sum(1 << int(x) for x in a[2:] if x >= 0))[0]
        )
        meta.append(
            (int(types[j]), round(float(delta[j]), 5), round(float(upside[j]), 3))
        )
    return moves, dict(
        labels=tags,
        features=meta,
        top=int(lv.argmax()),
        level=float(lv.max()),
        left=left,
    )
