"""Pre-specified second chance on the public action menu.
Called after the original D (or E) has declined to replace a command.
This module cannot call the game environment or inspect archives.
"""

import math

LIMIT = 0.020
DRAWS = 48
PHASE = "VERIFY104"


def nominate(r):
    if "estimate" not in r or r.get("accepted", False):
        return None
    a = r["estimate"]
    old = r["which"]
    assert a["count"] == 16 and bool(old) == ("proof" in r)
    # The first group includes EVERY 2 point apparent value opportunity.
    # The second group gives a failed confirmation a different challenger.
    ids = [
        j
        for j in range(1, len(a["wins"]))
        if j != old and a["valid"][j] and a["value"][j] - a["value"][0] >= LIMIT
    ]
    if not ids:
        return None
    deploy = [
        j
        for j in ids
        if not r["long"][j]
        and a["wins"][j] >= a["wins"][0]
        and tuple(r["alternatives"][j]) != tuple(r["alternatives"][0])
    ]
    if old and not deploy:
        return None

    def preference(j):
        return a["value"][j] - 0.25 * a["sigma"][j] / math.sqrt(a["count"]), -j

    j = max(deploy or ids, key=preference)
    return int(j), ("second" if old else "missed"), bool(deploy)


def accept(proof):
    assert proof["count"] == DRAWS and len(proof["wins"]) == 2
    v = float(proof["value"][1] - proof["value"][0])
    g = int(proof["wins"][1]) - int(proof["wins"][0])
    assert g == int(proof["gains"][1]) - int(proof["losses"][1])
    se = float(proof["sigma"][1]) / math.sqrt(DRAWS)
    return bool(all(proof["valid"]) and g >= 0 and v - 0.4 * se >= 0.006)
