"""Belief over the arrangement of Amber Acorn jokers from visible events only.

Incoming masked cards have no link to the originals. The inventory captured
on blind selection is sorted by public attributes, stripped of identifiers,
then assigned only by public size and sellability. Score updates occur on the
following turn, never on the turn they were produced. This is an approximation
when the public score depends on hidden stochastic effects.
"""

import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product

import numpy as np
from front import digest, native, pack

LIBSIG = "8fdc951630c97555ef696646522de561cd109151235c6658df819478a05cf632"
ART = "10d19c752df9e6121336b9715680113f7e7117dd32b1b7cb3d194900a9676bb9"
BOSS = "bl_final_acorn"


def library():
    return native("acorn")


def visible(c):
    assert (
        not c["face_down"] and c.get("key") and c.get("ability") and c.get("stickers")
    )
    return {k: v for k, v in c.items() if k != "id"}


def side(c):
    return c["shape"], bool(c["sellable"])


def hidden(c):
    if not c["face_down"]:
        return False
    assert not any(
        c.get(k) is not None
        for k in (
            "key",
            "front",
            "suit",
            "rank",
            "edition",
            "seal",
            "debuff",
            "cost",
            "sell_cost",
            "stickers",
            "ability",
        )
    )
    return True


def public(v):
    assert not {"seed", "rng", "trace", "won_after", "source"} & v.keys()
    # Never let a pseudonym hidden in the source packet seed the samples.
    q = dict(v)
    serial = 0
    for key in ("jokers", "hand", "play", "consumables"):
        cards = []
        for c in v[key]:
            serial += 1
            cards.append(dict(c, id=serial))
        q[key] = cards
    return q


def signature(v):
    return digest(public(v))


def same_number(a, b):
    return abs(float(a) - float(b)) <= 1.0e-5 + 1.0e-6 * max(
        abs(float(a)), abs(float(b))
    )


def fits(x, y):
    return (
        x
        and y
        and x["hand_type"] == y["hand_type"]
        and all(same_number(x[k], y[k]) for k in ("total", "mult", "chips"))
    )


def normalize(w):
    return w / np.sum(w)


def roster(v):
    if (
        v["phase"] != "blind_select"
        or v["game"]["blind_on_deck"] != "Boss"
        or v["game"]["ante"] != 8
    ):
        return None
    if v["blinds"]["Boss"]["key"] != BOSS:
        return None
    cards = v["jokers"]
    if not 1 <= len(cards) <= 12 or any(c["face_down"] for c in cards):
        return None
    return tuple(sorted(map(visible, cards), key=pack))


def assignments(cards, masks, cap):
    if len(cards) != len(masks) or not all(hidden(x) for x in masks):
        return [], 0
    src = defaultdict(list)
    dst = defaultdict(list)
    for i, c in enumerate(cards):
        src[side(c)].append(i)
    for j, c in enumerate(masks):
        dst[side(c)].append(j)
    if Counter(map(side, cards)) != Counter(map(side, masks)):
        return [], 0
    groups = list(dst)
    count = math.prod(math.factorial(len(src[g])) for g in groups)
    if count <= cap:
        variants = product(*(permutations(src[g]) for g in groups))
    else:
        s = int(digest([cards, list(map(side, masks))])[:16], 16)
        gen = np.random.default_rng(s)
        seen = set()
        while len(seen) < cap:
            seen.add(tuple(tuple(map(int, gen.permutation(src[g]))) for g in groups))
        variants = sorted(seen)
    out = []
    for variant in variants:
        indices = [None] * len(cards)
        for g, w in zip(groups, variant, strict=True):
            for i, j in zip(dst[g], w, strict=True):
                indices[i] = j
        assert len(set(indices)) == len(cards)
        out.append([cards[j] for j in indices])
    return out, count


@lru_cache(maxsize=15)
def hands(n):
    return [
        [0, -1, *ix, *([-1] * (5 - len(ix)))]
        for k in range(1, min(n, 5) + 1)
        for ix in combinations(range(n), k)
    ]


def alive(v):
    return (
        v["phase"] == "selecting_hand"
        and v["game"]["ante"] == 8
        and v["blind"]["key"] == BOSS
        and not v["blind"]["disabled"]
        and v["jokers"]
        and all(hidden(x) for x in v["jokers"])
        and all(not c["face_down"] for c in v["hand"])
        and 1 <= len(v["hand"]) <= 10
    )


class Tracker:
    def __init__(self, cards, spec, counts):
        self.start = cards
        self.spec = spec
        self.stats = counts
        self.index = 0
        self.free = 0
        self.pending = None
        self.candidates = None
        self.weights = None
        self.count = 0
        self.report = {}

    def update(self, v):
        if not alive(v):
            self.stats["unsupported"] += 1
            return False
        if self.index == 0:
            self.candidates, self.count = assignments(
                self.start, v["jokers"], self.spec.cap
            )
            if not self.candidates:
                self.stats["unmatched"] += 1
                return False
            self.weights = normalize(np.ones(len(self.candidates)))
            self.stats["initialized"] += 1
            self.stats["initial_worlds"] += len(self.candidates)
        else:
            assert self.pending is not None
            played, samples = self.pending
            self.pending = None
            wanted = list(map(side, v["jokers"]))
            same = []
            weights = []
            possible = []
            for prior, (result, js, phase) in zip(self.weights, samples, strict=True):
                if (
                    phase != "selecting_hand"
                    or list(map(side, js)) != wanted
                    or any(c["face_down"] for c in js)
                ):
                    continue
                possible.append(js)
                weights.append(prior)
                same.append(bool(played and fits(result, v["last_score"])))
            if not possible:
                self.stats["lost_projection"] += 1
                return False
            self.candidates = possible
            self.weights = normalize(np.asarray(weights))
            if played:
                self.stats["updates"] += 1
                if any(same):
                    self.stats["matched"] += 1
                    if not all(same):
                        self.stats["informative"] += 1
                        if self.spec.learn:
                            prior = self.weights
                            posterior = normalize(
                                prior * np.where(same, 1.0, self.spec.noise)
                            )
                            self.weights = posterior
                else:
                    self.stats["no_exact"] += 1
        self.report = dict(
            size=len(self.candidates),
            total=self.count,
            concentration=float(np.sum(self.weights**2)),
            index=self.index,
        )
        assert len(self.candidates) == len(self.weights) and np.isclose(
            self.weights.sum(), 1
        )
        return True

    def project(self, v):
        assert alive(v)
        q = public(v)
        groups = [pack(t).decode() for t in self.candidates]
        assert all(
            all("id" not in u and not u["face_down"] for u in g)
            for g in self.candidates
        )
        return library().Batch.acorn(
            pack(q).decode(), groups, self.free, int(self.index)
        )

    def advance(self, world, cmd):
        assert self.pending is None
        n = len(self.weights)
        self.free = self.free + 1 if cmd[0] in (15, 16, 17, 18, 19, 20) else 0
        assert self.free <= 3
        try:
            world.step(list(range(n)), [list(map(int, cmd))] * n)
        except ValueError:
            # Some consumables give a different button state in an assumed
            # permutation. Keep the real action, abandon further interventions.
            self.stats["inconsistent_menu"] += 1
            return False
        self.pending = (cmd[0] == 0, [json.loads(s) for s in world.signal()])
        self.index += 1
        return True

    def scores(self, world, n, actions=None):
        m = len(self.weights)
        if actions is None:
            actions = hands(n)
        width = len(actions)
        scores, legal = world.finished(list(range(m)), n, actions)
        x = np.frombuffer(scores, np.float32).reshape(m, width, 8)
        mask = np.frombuffer(legal, bool).reshape(m, width) & (x[:, :, 0] == 1)
        assert np.isfinite(x).all()
        keep = mask.all(axis=0)
        # Select a single action for the whole information set.
        passed = (self.weights[:, None] * x[:, :, 5]).sum(0)
        amount = (self.weights[:, None] * x[:, :, 4].clip(0, 1)).sum(0)
        self.stats["previews"] += width * m
        return keep, passed, amount
