"""Optional cursor rule for a flat mouse layout, separate from the official
action set. Commit to one visible index and one edge before the game advances.
The actor sees only that decision, never where the chosen joker would have landed.
"""

import math
from functools import lru_cache

import amber16 as A
import pulse16 as P


def eligible(v):
    known = A.roster(v)
    if not known or not 2 <= len(known) <= 10:
        return False
    if any(c["stickers"]["pinned"] for c in known):
        return False
    # Don't try to track cards when a blind choice can immediately alter the
    # inventory, bypass the shuffle, or leave a single joker behind.
    if any(
        c["key"]
        in (
            "j_riff_raff",
            "j_ceremonial",
            "j_madness",
            "j_chicot",
            "j_marble",
            "j_cartomancer",
        )
        for c in known
    ):
        return False
    return True


def heuristic(v):
    if not eligible(v):
        return None
    # Prefer a multiplier on the right; preserve a leftmost powerful additive
    # source when xMult is unavailable. No query of the future order.
    values = []
    for i, c in enumerate(v["jokers"]):
        a = c["ability"]
        k = c["key"]
        x = a.get("x_mult") or 1
        if k == "j_luchador" and c["sellable"]:
            return i, True
        if c["debuff"]:
            continue
        if not isinstance(x, (int, float)):
            x = 1
        extra = a.get("extra")
        if (
            isinstance(extra, (float, int))
            and 1.0 < extra < 10
            and k
            in (
                "j_hologram",
                "j_campfire",
                "j_lucky_cat",
                "j_constellation",
                "j_vampire",
                "j_glass",
                "j_yorick",
            )
        ):
            x = max(x, extra)
        if k in (
            "j_blackboard",
            "j_card_sharp",
            "j_duo",
            "j_acrobat",
            "j_cavendish",
            "j_drivers_license",
            "j_order",
            "j_tribe",
            "j_family",
            "j_trio",
            "j_flower_pot",
            "j_hit_the_road",
            "j_baron",
            "j_seeing_double",
            "j_baseball",
            "j_stencil",
            "j_ramen",
        ):
            x = max(2, x)
        if c["edition"] == "polychrome":
            x *= 1.5
        if x > 1:
            values.append((math.log(x) + 0.02 * i, i, True))
    if values:
        _, j, right = max(values)
        return j, right
    return len(v["jokers"]) - 1, True
