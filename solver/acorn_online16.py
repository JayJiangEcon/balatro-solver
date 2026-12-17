"""Public decision layer for an asynchronous full-game actor.
No trace discovery, truth matching or rewriting earlier commands. The ordinary
mode needs only the public inventory, scores and ordinary legal commands. A UI
transport can separately implement hold, committed, watch and take.
"""

import json
from pathlib import Path

import amber16 as A
import display16 as D
import mouse16 as M
import numpy as np
from front import sha


def strategy(name):
    if name == "edge":
        spec = D.recipe("holdscore")
    else:
        spec = D.recipe(name)
    spec.edge_only = name == "edge"
    spec.name = name
    return spec


class NoCursor:
    # Host for the normal action interface. It cannot request either gesture.
    def __init__(self):
        self.committed = {}
        self.cues = {}
        self.watching = set()

    def take(self, lane):
        return None


class Online(D.Research):
    def __init__(self, name, display=None):
        spec = strategy(name)
        if display is None:
            if spec.drag or spec.read:
                raise ValueError("opt in to a UI transport for that mode")
            display = NoCursor()
        super().__init__(spec, display)
        self.seen = {}
        self.turn = -1

    def choose(self, p, commands, tick):
        assert int(tick) == self.turn + 1
        self.turn = int(tick)
        assert len(set(p.ids)) == p.n and commands.shape == (p.n, 7)
        # Existing invisible rows and pending swaps advance before new lanes
        # arrive. Never call the single-transition initialization path.
        commands = super().apply(p, commands, tick + 1)
        ages = np.rint(p.f[:, 10] * 8).astype(int)
        selected = np.flatnonzero((commands[:, 0] == 2) & (ages == 8))
        if not len(selected):
            return commands
        lanes = [int(p.ids[j]) for j in selected]
        for i, lane, text in zip(selected, lanes, p.bank.views(lanes), strict=True):
            v = json.loads(text)
            assert (
                v["phase"] == "blind_select"
                and v["game"]["ante"] == 8
                and p.legal[i, 2]
            )
            if (
                v["game"]["blind_on_deck"] != "Boss"
                or v["blinds"]["Boss"]["key"] != A.BOSS
            ):
                continue
            assert lane not in self.seen and lane not in self.models
            self.seen[lane] = int(tick)
            self.stats["selected"] += 1
            grip = M.heuristic(v) if self.spec.drag else None
            if grip:
                slot, right = grip
                done = slot == (len(v["jokers"]) - 1 if right else 0)
                self.stats["started_at_edge"] += int(done)
                if not done and self.spec.edge_only:
                    grip = None
            if grip:
                self.host.hold(lane, *grip)
                self.selections[lane] = grip
                self.stats["grabbed"] += 1
            if self.spec.plan and A.roster(v):
                self.models[lane] = D.OneCard(v, self.spec, self.stats, grip)
        return commands

    def result(self):
        result = super().result()
        assert all(k in self.seen for k in self.selections)
        assert all(
            r["i"] in self.seen and r["t"] > self.seen[r["i"]] for r in self.edits
        )
        return dict(result, selection=self.seen)


def files():
    return [Path(__file__)]


def signature(name):
    assert name == "score"
    return dict(mode=name, overlay=None, code={})
