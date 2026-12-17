"""A legal public-information plan for Amber Acorn. The model never gets
a true position for a hidden joker. The same swaps and same play must be
chosen simultaneously for all hypotheses. Ties prefer the original move."""

from functools import lru_cache
from types import SimpleNamespace

import amber16 as A
import numpy as np


def recipe():
    return SimpleNamespace(
        name="amberA",
        cap=40,
        noise=0.04,
        learn=True,
        limit=3,
        max_orders=48,
        max_rows=640,
        early_p=0.84,
        early_gain=0.07,
        last_gain=0.07,
        lib=A.LIBSIG,
        extra=[],
    )


@lru_cache(maxsize=1200)
def orders(n, slots, budget, cap):
    origin = tuple(range(n))
    out = {origin: ()}
    layer = [origin]
    for _ in range(budget):
        nxt = []
        for state in layer:
            for j in slots:
                ref = list(state)
                ref[j], ref[j - 1] = ref[j - 1], ref[j]
                key = tuple(ref)
                if key in out:
                    continue
                out[key] = out[state] + ((15, j, -1, -1, -1, -1, -1),)
                nxt.append(key)
                if len(out) >= cap:
                    return list(out.values())
        layer = nxt
    return list(out.values())


def legal(p, i, act):
    k, j = act[:2]
    if not p.legal[i, k]:
        return False
    if k == 15:
        return p.objects[i, k, p.shape[0] + j]
    assert k == 0
    _, s = p.bank.pointer([p.ids[i]], p.shape, [act])
    return bool(np.frombuffer(s, bool)[-1])


def candidates(p, i, v, track):
    spec = track.spec
    size = len(v["jokers"])
    if not p.legal[i, 15] or any(j["stickers"]["pinned"] for j in track.start):
        return [()]
    slots = tuple(t for t in range(1, size) if p.objects[i, 15, p.shape[0] + t])
    return orders(size, slots, min(spec.limit, 3 - track.free), spec.max_orders)


def assess(world, track, n, menu, plays):
    num = len(track.weights)
    width = len(plays)
    # Keep the native complete-subset grid below its 262144-pair bound.
    cap = max(1, min(track.spec.max_rows, 262144 // width) // num)
    assert cap * width * num <= 262144
    all_scores = []
    all_credit = []
    negative = []
    for off in range(0, len(menu), cap):
        group = menu[off : off + cap]
        shape = (len(group), num, width)
        ids = list(range(num)) * len(group)
        pieces = world.copy(ids)
        ids = list(range(len(ids)))
        for step in range(max(map(len, group))):
            active = []
            cmds = []
            for j, moves in enumerate(group):
                if step >= len(moves):
                    continue
                active.extend(range(j * num, (j + 1) * num))
                cmds.extend([list(moves[step])] * num)
            status = pieces.step(active, cmds)
            assert all(row[0] == 1 and not row[4] and row[5] <= 3 for row in status)
        dims, _, _ = pieces.observe(ids)
        assert dims[0] == n
        a, b = pieces.finished(ids, n, plays)
        grid = np.frombuffer(a, np.float32).reshape(*shape, 8)
        ok = np.frombuffer(b, bool).reshape(shape) & (grid[:, :, :, 0] == 1.0)
        assert np.isfinite(grid).all()
        passed = (grid[:, :, :, 5] * track.weights[None, :, None]).sum(1)
        ratio = (grid[:, :, :, 4].clip(0, 1) * track.weights[None, :, None]).sum(1)
        all_scores.append(passed)
        all_credit.append(ratio)
        negative.append(~ok.all(1))
        track.stats["swapped_grid"] += int(np.prod(shape))
    return tuple(
        np.concatenate(xs, axis=0) for xs in (all_scores, all_credit, negative)
    )


def decide(p, i, v, track, world, old):
    if old[0] not in (0, 1) or not p.legal[i, 0]:
        return
    spec = track.spec
    n = len(v["hand"])
    left = v["current_round"]["hands_left"]
    discard = v["current_round"]["discards_left"]
    final = left == 1
    if old[0] == 1 and not final:
        return
    keep = old[0] == 0
    actions = A.hands(n)
    if keep:
        assert old in actions
        plays = [old] + [a for a in actions if a != old]
    else:
        plays = actions
    if not final:
        if not keep:
            return
        # Keep the actor's selected cards between hands: change only order.
        plays = [old]
    menu = candidates(p, i, v, track)
    if len(menu) == 1 and not final:
        return
    if keep:
        _, c, s = track.scores(world, n, [old])
        if c[0] > 0.999:
            return
    cover, credit, invalid = assess(world, track, n, menu, plays)
    current = cover[0, 0] if keep else 0.0
    cl = credit[0, 0] if keep else 0.0
    cost = np.array([len(a) for a in menu])[:, None]
    if final:
        scores = cover + 0.00001 * credit - 0.001 * cost
        permit = (
            (cover >= current + spec.last_gain) if keep else (cover >= spec.early_p)
        )
    else:
        scores = credit + 0.10 * cover - 0.005 * cost
        permit = ((cover >= current - 0.005) & (credit >= cl + spec.early_gain)) | (
            cover >= current + 0.2
        )
    if keep:
        permit[0, 0] = False
    eligible = ~invalid & permit
    if not eligible.any():
        return
    a, b = np.unravel_index(np.where(eligible, scores, -1).argmax(), scores.shape)
    commands = [list(t) for t in menu[a]] + [plays[b]]
    if not legal(p, i, commands[0]):
        return
    if not legal(p, i, commands[-1]):
        return
    detail = dict(
        kind="amber_order" if a else "amber_play",
        base=float(current),
        after=float(cover[a, b]),
        credit_before=float(cl),
        credit_after=float(credit[a, b]),
        permutations=len(menu),
        moves=len(plays),
        cost=len(commands) - 1,
        last=bool(final),
        discards=discard,
        **track.report,
    )
    return commands, detail
