"""Search still-winning hands for income and growth. Low-roll screens are
proposals only. Preserve public action order, and verify signed comparisons
before changing a live decision. No live game given to the simulator."""

from functools import lru_cache

import after20 as A
import numpy as np
import plays16 as draw
from front import native

FIELDS = "mask hand score cash items jokers new_jokers chips mult logx deck perma changed levels wallet pending".split()


def library():
    return native("finish")


def eligible(p, cmd):
    from late_hands_u35 import visible

    slots = np.flatnonzero(cmd[:, 0] == 0)
    if not len(slots):
        return []
    widths, hidden = visible(p, slots)
    use = slots[(widths > 0) & (widths <= 10) & ~hidden]
    if not len(use):
        return []
    val, mask = p.preview(cmd, use)
    final = (np.rint(p.f[use, 10] * 8) >= 8) & (p.f[use, 130:133].argmax(1) == 2)
    return use[
        mask[:, -1] & (val[:, -1, 0] > 0.5) & (val[:, -1, 5] > 0.5) & ~final
    ].tolist()


def outputs(p, cmd, rows, stats):
    if not rows:
        return {}
    texts = p.bank.views([p.ids[j] for j in rows])
    bits = [A.index_of_move(cmd[j]) for j in rows]
    raw = library().evaluate(texts, bits, True)
    result = {}
    for i, b, array in zip(rows, bits, raw, strict=True):
        tab = np.frombuffer(array, dtype=np.float64).reshape(-1, len(FIELDS))
        if not len(tab):
            stats["unavailable"] += 1
            continue
        assert (
            np.isfinite(tab).all()
            and tab[0, 0] == b
            and len(set(tab[:, 0].astype(int))) == len(tab)
        )
        assert np.array_equal(tab[:, 3], tab[:, 14] + tab[:, 15])
        stats["positions"] += 1
        stats["options"] += len(tab)
        if len(tab) > 1:
            result[i] = tab
    return result


def margins(tab):
    # cash at the next shop, items, scaled permanent bonuses on held jokers,
    # permanent deck chips, and hand levels. No score beyond the clear is paid.
    q = tab - tab[0]
    stable = (q[:, 5] == 0) & (q[:, 6] == 0) & (q[:, 10] == 0) & (q[:, 12] <= 0)
    # Preserve consumable family if both endings award the same nonzero count.
    safety = stable & np.all(q[:, [3, 4, 7, 8, 9, 11, 13]] >= -1.0e-7, axis=1)
    safety &= (tab[:, 4] == 0) | (q[:, 4] > 0) | (q[:, 1] == 0)
    d = q[:, 3]
    extras = q[:, 4]
    scaling = (
        q[:, 7] / 9.0
        + q[:, 8] * 0.75
        + q[:, 9] * 11.0
        + q[:, 11] * 0.05
        + q[:, 13] * 1.8
    )
    opportunity = d + extras * 3.0 + scaling
    value = np.where(safety, opportunity, 0.0)
    return q, safety, value


def choose(tab, minimum):
    q, safety, value = margins(tab)
    available = np.flatnonzero(safety & (value >= minimum))
    if not len(available):
        return []
    out = []
    # Preserve a same-family solution when another family is available.
    # The semantic choice is passed to an independent evaluation.
    for rank in (
        value,
        q[:, 3],
        q[:, 7] / 9.0 + q[:, 8] * 0.75 + q[:, 9] * 11.0,
        q[:, 4],
        value * (tab[:, 1] == tab[0, 1]),
    ):
        slot = available[int(np.argmax(rank[available]))]
        if rank[slot] <= 1.0e-7:
            continue
        ix = available[np.isclose(rank[available], rank[slot], rtol=0.0, atol=1.0e-7)]
        if len(ix) > 1:
            best = value[ix].max()
            ix = ix[value[ix] == best]
            near = [(int(tab[i, 0]) ^ int(tab[0, 0])).bit_count() for i in ix]
            slot = ix[int(np.argmin(near))]
        if int(slot) not in out:
            out.append(int(slot))
    return [0] + out if out else []


def moves(p, i, tab, rows):
    return [draw.play(tab, draw.number(p, i), int(j), 0) for j in rows]
