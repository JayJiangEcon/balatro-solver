"""Bridge between local executable commands and the flattened pointer menu.

Use the actual observation's padded capacity. Preview a local consumable or
pack slot via its global entity index at every target prefix. Hand indices stay
local. The actor still executes the original, unshifted source index.
"""

import numpy as np


def global_slot(shape, kind, slot):
    if kind not in (11, 14) or type(slot) is not int or slot < 0:
        raise ValueError("expected local button")
    n = 2 if kind == 11 else 4
    if slot >= shape[n]:
        raise ValueError("invalid local button")
    return int(sum(shape[:n])) + slot


def valid(p, i, actions):
    if not len(actions):
        return np.zeros(0, bool)
    widths = tuple(map(int, p.shape))
    a = np.array(actions, np.int32, copy=True)
    if a.shape != (len(actions), 7):
        raise ValueError("seven fields required")
    ok = np.ones(len(a), bool)
    links = {}
    prefixes = []
    queries = []
    for k, act in enumerate(a.tolist()):
        kind, slot, *members = act
        source = global_slot(widths, kind, slot)
        if not (p.legal[i, kind] and p.objects[i, kind, source]):
            ok[k] = False
            continue
        target = [j for j in members if j >= 0]
        if (
            not target
            or sorted(set(target)) != target
            or target[-1] >= widths[0]
            or members != target + [-1] * (5 - len(target))
        ):
            ok[k] = False
            continue
        for j, select in enumerate(target + [widths[0]]):
            key = (kind, source, *target[:j], *([-1] * (5 - j)))
            if key not in links:
                links[key] = len(prefixes)
                prefixes.append(list(key))
            queries.append((k, links[key], select))
    if prefixes:
        _, raw = p.bank.pointer([p.ids[i]] * len(prefixes), widths, prefixes)
        mask = np.frombuffer(raw, bool).reshape(len(prefixes), widths[0] + 1)
        for example, origin, dst in queries:
            if not mask[origin, dst]:
                ok[example] = False
    return ok


def check(p, i, t, j, pairs):
    if not pairs:
        return []
    actions = [[int(t), int(j), int(a), int(b), -1, -1, -1] for a, b, k in pairs]
    allowed = valid(p, i, actions)
    return [(a, q[2]) for a, q, ok in zip(actions, pairs, allowed, strict=True) if ok]
