"""Read a single scoring display, then forget every ID. A pulse contains
only (slot, +chips/+Mult/xMult category, quantized amount) on an Acorn hand.
The scorer and the live policy consume no other per-slot event information.
The usual net still never sees a raw event or a joker identity behind a back.
"""

import json
from collections import Counter
from functools import lru_cache

import amber16 as A
import numpy as np
from front import native, pack

SIG = "d7df34b0304b3408e6f1895a61e18f96ce11233b7b4c0ee366d0141a551996e3"
BRIDGE = "8b4b6f9b87acb0e8989d3611da1360ce64cc4b19865f722f30c2c3972d87513d"


def library():
    return native("score")


def key(row, mode):
    if mode == "position":
        return tuple((p,) for p, t, a in row)
    if mode == "class":
        return tuple((p, t) for p, t, a in row)
    assert mode == "amount"
    return tuple((p, t, a) for p, t, a in row)


def weights_update(weights, traces, actual, mode, noise, stats):
    label = key(actual, mode)
    assert len(traces) == len(weights) > 0
    assert all(
        all(0 <= q[0] < 12 and 0 <= q[1] < 3 and 0 <= q[2] <= 9999 for q in events)
        for events in [actual, *traces]
    )
    if not label:
        return weights
    equal = np.asarray([key(row, mode) == label for row in traces])
    stats["read_" + mode] += 1
    if equal.any():
        stats["seen_" + mode] += 1
        if not equal.all():
            stats["changed_" + mode] += 1
            weights = A.normalize(weights * np.where(equal, 1.0, noise))
    return weights


class Model(A.Tracker):
    """An update is supplied at the next decision only. Track in parallel the
    counterfactual score-only prior for calibration on the same visible states."""

    def __init__(self, cards, spec, counts):
        super().__init__(cards, spec, counts)
        self.display = None
        self.world_pulses = None
        self.mass = {m: None for m in ("score", "position", "class", "amount")}

    def project(self, v):
        assert A.alive(v) and v.get("last_play") is None
        q = A.public(v)
        groups = [pack(t).decode() for t in self.candidates]
        return library().Batch.acorn(
            pack(q).decode(), groups, self.free, int(self.index)
        )

    def incorporate(self, v, display):
        pending = self.pending
        masses = self.mass.copy()
        if pending:
            self.weights = masses["score"]
        if not self.update(v):
            return False
        if pending is None:
            self.mass = {k: self.weights.copy() for k in self.mass}
            assert display is None
            return True
        played, frames = pending
        pattern = list(map(A.side, v["jokers"]))
        valid = [
            i
            for i, (old_score, js, phase) in enumerate(frames)
            if phase == "selecting_hand"
            and list(map(A.side, js)) == pattern
            and not any(c["face_down"] for c in js)
        ]
        assert len(valid) == len(self.candidates) > 0
        retained = np.array(valid, int)
        prior = A.normalize(masses["score"][retained])
        # The likelihood from the end-of-hand score is common to all arms.
        ratio = self.weights / prior
        self.mass["score"] = self.weights.copy()
        if played:
            assert len(self.world_pulses) == len(frames) and display is not None
            rows = [self.world_pulses[i] for i in valid]
            self.stats["displayed"] += len(display)
        else:
            assert display is None
        for mode in ("position", "class", "amount"):
            w = A.normalize(masses[mode][retained] * ratio)
            if played:
                w = weights_update(
                    w, rows, display, mode, self.spec.pulse_noise, self.stats
                )
            self.mass[mode] = w
        self.weights = self.mass[self.spec.mode].copy()
        assert np.isclose(self.weights.sum(), 1.0)
        self.report["concentration"] = float(np.sum(self.weights**2))
        return True

    def advance(self, world, cmd):
        assert not self.pending
        n = len(self.weights)
        ids = list(range(n))
        self.free = self.free + 1 if int(cmd[0]) in (15, 16, 17, 18, 19, 20) else 0
        played = cmd[0] == 0
        if played:
            world.watch_score(ids)
        try:
            status = world.step(ids, [list(map(int, cmd))] * n)
        except ValueError:
            self.stats["inconsistent_menu"] += 1
            return False
        self.predicted_clear = np.array([int(q[3] or q[0] == 2) for q in status])
        self.world_pulses = world.read_score(ids) if played else None
        self.pending = (played, [json.loads(s) for s in world.signal()])
        self.index += 1
        return True
