"""What durable resource can strong purple/blue and economy cards copy?
Inspect the public layout only. Always bind left and right under the current
screen order and verify exact target masks before calling the engine."""

import json
from collections import Counter
from itertools import combinations
from types import SimpleNamespace

import numpy as np


def clear(c):
    return not c.get("face_down") and c.get("key") is not None


def plain(c):
    return (
        clear(c)
        and c["key"] == "c_base"
        and not c["seal"]
        and not c["edition"]
        and not c["ability"].get("perma_bonus")
    )


def useful(c):
    if not clear(c):
        return None
    if c["seal"] == "Blue":
        return "Blue"
    if c["seal"] == "Purple":
        return "Purple"
    if c["edition"]:
        return "Edition"
    if c["key"] == "m_gold":
        return "Gold"
    if c["key"] in ("m_lucky", "m_steel"):
        return "Bonus"
    return "Base"


def objects(v):
    for i, c in enumerate(v["consumables"]):
        if c["key"] == "c_death":
            yield 11, i, c
    if v.get("pack"):
        for i, c in enumerate(v["pack"]["cards"]):
            if c["key"] == "c_death":
                yield 14, i, c


def direct(v):
    return [
        (i, j, useful(b))
        for (i, a), (j, b) in combinations(enumerate(v["hand"]), 2)
        if plain(a) and useful(b) not in ("Base", None)
    ]


def legal(p, i, t, j):
    offset = p.shape[0] + p.shape[1] if t == 11 else sum(p.shape[:4])
    return p.legal[i, t] and p.objects[i, t, offset + j]


def check(p, i, t, j, pairs):
    if not pairs or not legal(p, i, t, j):
        return []
    cmd = [[int(t), int(j), int(a), int(b), -1, -1, -1] for a, b, k in pairs]
    _, ok = p.bank.pointer([p.ids[i]] * len(cmd), p.shape, cmd)
    valid = np.frombuffer(ok, bool).reshape(len(cmd), p.h + 1)[:, -1]
    return [(cmd[r], pairs[r][2]) for r in np.flatnonzero(valid)]
