"""Lightweight local test after prepare.py. One public observation, no rollouts."""

from pathlib import Path
import importlib
import os
import sys

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solver"))

import numpy as np
import torch
import decision
import grid16
import play
import plays16
from front import native
from decode16 import Decode
from positions import Packed


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for name in ("core", "finish", "draw", "acorn", "score"):
        native(name)
    for name in play.POLICIES.values():
        module = importlib.import_module("candidate_" + name)
        module.Policy(module.recipe(), Decode(256))
    batch = native("core").Batch(["red"], ["PUBLIC01"])
    batch.step([0], [[2, -1, -1, -1, -1, -1, -1]])
    packet = Packed(batch, [0])
    original = batch.hashes([0])
    assert packet.h == 8 and packet.legal[0, 0]
    moves = grid16.subsets(packet.h)
    assert len(moves) == 218
    fast, ok = grid16.grid(batch, packet.shape, [0], moves)
    normal, mask = decision.score(batch, packet.shape, [0] * len(moves), moves)
    np.testing.assert_array_equal(ok, mask)
    np.testing.assert_array_equal(fast[ok], normal[mask, :8])
    assert 0 in plays16.tables(packet, [0], worlds=2)
    assert original == batch.hashes([0])
    print(
        f"OK | {len(play.POLICIES)} search configurations | {len(moves)} previews | original state intact"
    )


if __name__ == "__main__":
    main()
