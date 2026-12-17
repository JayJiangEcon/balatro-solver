"""Verify all published rows, pairings, stepwise changes and deck tables.

No third-party packages or model files are required. The original batch hashes
are commitments for later comparison, not proof of the private replay contents.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from math import comb, sqrt
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "results"
FILES = {
    "paired.csv": "0e596d71519b67d1411b735ea39114e8cfae6671bf45d6ceb3672380b83083de",
    "blocks.csv": "5f742115b0281115c63e1e3db905f233d59c6c9dfaa12165320e4b839d10e68f",
}
DECKS = "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic".split()
PANELS = {
    "main": (84, 108, dict(raw=1788, two=1839, B=1903, D=1933, **{"D-finish": 1944})),
    "earlier": (
        60,
        84,
        {"two": 1813, "B": 1876, "D": 1900, "E": 1908, "E-review": 1923},
    ),
    "red": (28, 52, dict(raw=1925, two=1972, B=2053, D=2060)),
    "blue": (12, 24, dict(raw=1147, two=1155, B=1189, D=1191)),
    "pilot": (
        0,
        3,
        {
            "raw": 226,
            "two": 233,
            "D": 250,
            "E": 250,
            "E-review": 248,
            "F": 247,
            "G": 245,
        },
    ),
}


def read(name):
    p = ROOT / name
    if sha256(p.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Data digest mismatch in {p.name}")
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=2.241402727604947):
    """Two-sided 97.5% Wilson limits for one direction of a flip."""
    rate = k / n
    center = rate + z * z / (2 * n)
    radius = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return (center - radius) / denom, (center + radius) / denom


def pairs(rows, ref, alt):
    """Conservative paired bounds via two Wilson intervals and an exact sign test."""
    diff = [int(x[alt]) - int(x[ref]) for x in rows]
    g, l, n = diff.count(1), diff.count(-1), len(diff)
    d = (g - l) / n
    gain, loss = wilson(g, n), wilson(l, n)
    discordant = g + l
    p = min(
        1.0,
        2 * sum(comb(discordant, i) for i in range(min(g, l) + 1)) / (2**discordant),
    )
    return g, l, 100 * d, 100 * (gain[0] - loss[1]), 100 * (gain[1] - loss[0]), p


def check():
    rows = read("paired.csv")
    hashes = {}
    summary = {}
    for x in read("blocks.csv"):
        key = (x["panel"], int(x["block"]), x["policy"])
        sig = x["original_npz_sha256"]
        assert key not in summary and re.fullmatch("[a-f0-9]{64}", sig)
        # If a refinement never fires, both policies can have identical archives.
        assert hashes.setdefault(sig, key[:2]) == key[:2]
        assert int(x["locked"]) == 0
        summary[key] = int(x["wins"])
    policies = set().union(*(set(x[2]) for x in PANELS.values()))
    grouped = defaultdict(list)
    for x in rows:
        name = x["panel"]
        block = int(x["block"])
        lo, hi, methods = PANELS[name]
        assert lo <= block < hi and not x["locked"]
        for method in policies:
            assert x[method] in (("0", "1") if method in methods else ("",))
        grouped[name, block].append(x)
    for name, (lo, hi, methods) in PANELS.items():
        for block in range(lo, hi):
            batch = grouped.pop((name, block))
            assert sorted(int(x["row"]) for x in batch) == list(range(120))
            counts = {name: 120} if name in ("blue", "red") else dict.fromkeys(DECKS, 8)
            assert Counter(x["deck"] for x in batch) == counts
            for method in methods:
                assert sum(int(x[method]) for x in batch) == summary.pop(
                    (name, block, method)
                )
        for method, expected in methods.items():
            assert sum(int(x[method]) for x in rows if x["panel"] == name) == expected
    assert not grouped and not summary
    cases = [x for x in rows if x["panel"] == "main"]
    assert pairs(cases, "raw", "D-finish")[:2] == (225, 69)
    assert pairs(cases, "D", "D-finish")[:2] == (17, 6)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--by-deck", action="store_true")
    parser.add_argument(
        "--panel",
        choices=PANELS,
        help="Select a panel to display. All data are always checked.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required. Remove -O or PYTHONOPTIMIZE.")
    rows = check()
    print(f"OK | {len(rows):,} starts | {len(read('blocks.csv')) * 120:,} outcomes")
    for name, (_, _, methods) in PANELS.items():
        if args.panel and name != args.panel:
            continue
        batch = [x for x in rows if x["panel"] == name]
        print(f"\n{name} | {len(batch)} starts per policy")
        for k, v in methods.items():
            print(f"  {k:<10} {v:4}/{len(batch)}  {v / len(batch):7.2%}")
        labels = list(methods)
        tests = [(labels[0], labels[-1]), *zip(labels, labels[1:])]
        if name == "pilot":
            tests = [(labels[0], alt) for alt in labels[1:]]
        for ref, alt in tests:
            g, l, d, a, b, p = pairs(batch, ref, alt)
            print(
                f"  {ref} -> {alt} | gained {g}, lost {l} | {d:+.2f} pp | 95% [{a:+.2f},{b:+.2f}] | p={p:.4g}"
            )
        if args.by_deck:
            print("deck,n," + ",".join(labels))
            for deck in DECKS:
                sub = [x for x in batch if x["deck"] == deck]
                if sub:
                    print(
                        deck,
                        len(sub),
                        *(sum(int(x[k]) for x in sub) for k in labels),
                        sep=",",
                    )


if __name__ == "__main__":
    main()
