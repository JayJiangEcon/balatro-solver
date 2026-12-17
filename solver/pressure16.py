"""A short-term risk estimate activates a visible tactical plan, regardless of hand family.
No search over future engine trajectories. Reassess the actual hand after every draw.
Keep the previous last-two-hand search where it already applies.
"""

import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
from battle16 import DRAWLIB, HERE, RISK, Judge, model_path, number, sha, tables
from line16 import basic


def spec_for(name):
    assert name == "holdA"
    return SimpleNamespace(
        name=name,
        draws=12,
        risk_hash=RISK,
        drawlib=DRAWLIB,
        threshold=0.072,
        mode="hold",
        development=False,
        extra=[],
    )


def candidate_rows(p, cmd, armed=None):
    counts = np.rint(10 * p.f[:, 13:15]).astype(int)
    ok = np.isin(cmd[:, 0], [0, 1]) & ((counts[:, 0] > 2) | (counts[:, 1] > 0))
    if armed is None:
        return np.flatnonzero(ok).tolist()
    return [int(i) for i in np.flatnonzero(ok) if p.ids[i] not in armed]


def predict(gate, net, p, mem, rows):
    if not rows:
        return {}
    m = mem[rows]
    x = net.predict_win_prob(m).cpu().numpy()
    values = gate.score(p, rows, x, m.cpu().numpy())
    return dict(zip(rows, values.tolist(), strict=True))
