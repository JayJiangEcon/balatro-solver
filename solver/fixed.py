"""An opt-in validation decoder. Does not change the running trial or the network.
Bucket capacity depends only on each public row. Both encoder and pointer have
fixed matrix dimensions inside each bucket, including when other games end.
"""

from collections import defaultdict
from copy import copy
from functools import lru_cache

import numpy as np
import torch

WIDTHS = (15, 19, 7, 9, 15)
NORMAL = (12, 8, 4, 8, 5)
BATCH = 128


def sizes(shape):
    return [235] + [u * v for u, v in zip(shape, WIDTHS)] + [5, 116, 4 * sum(shape), 3]


def counts(p):
    offset = sum(p.w[:6])
    return p.f[:, offset : offset + 5].astype(int)


def bucket(row):
    return tuple(
        default if size <= default else ((int(size) + 3) // 4) * 4
        for size, default in zip(row, NORMAL)
    )


@lru_cache(maxsize=2048)
def offsets(old, new):
    assert len(old) == len(new) == 5 and all(i >= 1 for i in old + new)

    def columns(shape):
        cut = np.cumsum([0] + sizes(shape))
        fixed = [np.arange(cut[i], cut[i + 1]) for i in (0, 6, 7, 9)]
        flat = []
        entities = []
        for i, (w, n) in enumerate(zip(WIDTHS, map(min, old, new))):
            start = sum(shape[:i])
            t = np.arange(start, start + n)
            flat.append(cut[i + 1] + np.arange(n * w))
            flat.append(cut[8] + (t[:, None] * 4 + np.arange(4)).reshape(-1))
            entities.append(t)
        masks = np.r_[
            np.arange(23),
            23
            + (
                np.arange(23)[:, None] * sum(shape) + np.concatenate(entities)[None, :]
            ).reshape(-1),
        ]
        return np.concatenate(fixed + flat), masks

    old_x, old_m = columns(old)
    new_x, new_m = columns(new)
    return old_x, old_m, new_x, new_m


def resize(p, ix, shape, capacity=None):
    ix = np.asarray(ix, int)
    n = len(ix)
    assert n > 0 and np.all(counts(p)[ix] <= np.asarray(shape))
    if capacity is None:
        capacity = n
    assert capacity >= n
    a, b, c, d = offsets(tuple(p.shape), tuple(shape))
    q = copy(p)
    q.n = capacity
    q.w = sizes(shape)
    q.shape = list(shape)
    q.e = sum(shape)
    q.h = shape[0]
    q.f = np.zeros((capacity, sum(q.w)), np.float32)
    q.mask = np.zeros((capacity, 23 * (q.e + 1)), bool)
    q.f[:n, c] = p.f[np.ix_(ix, a)]
    q.mask[:n, d] = p.mask[np.ix_(ix, b)]
    # Duplicate only tensors in spare rows. The game engine sees actual seats once.
    if capacity > n:
        q.f[n:] = q.f[0]
        q.mask[n:] = q.mask[0]
    q.ids = [int(p.ids[i]) for i in ix]
    q.legal = q.mask[:, :23]
    q.objects = q.mask[:, 23:].reshape(capacity, 23, q.e)
    q.meta = q.f[:, -3:].astype(int)
    return q


@torch.inference_mode()
def decode(net, p, prev, n, trace=None, track=None):
    device = prev.device
    cap = p.n
    global_f, cards, c, x, econ, mask, entities = p.tensors(device)
    mem, ent, _, _ = net.encode_state(
        global_f,
        *cards,
        c,
        stake_ids=torch.full((cap,), 8, device=device),
        extra_global=x,
        prev_ctx=prev,
    )
    logits = net.score_type(mem, mask)
    kind = logits.argmax(1)
    use = entities[torch.arange(cap, device=device), kind]
    has = use.any(1)
    scores = net.score_entity(mem, ent, econ, kind, use)
    slot = scores.argmax(1)
    base = torch.stack([kind, torch.where(has, slot, -1)], 1).cpu().numpy()
    cmd = np.full((cap, 7), -1, np.int32)
    cmd[:, :2] = base
    if trace is not None:
        trace["type"] = logits[track].cpu().tolist()
        trace["target"] = scores[track].cpu().tolist()
        trace["steps"] = []
    todo = np.flatnonzero(np.isin(base[:n, 0], [0, 1, 11, 14]))
    if len(todo):
        state = net.init_card_state(mem, ent, kind, slot, has)
        hand = ent[:, : p.h]
        for j in range(5):
            if len(todo) == 0:
                break
            feat, legal = p.preview(cmd, todo)
            active = legal[:, :-1].any(1)
            todo = todo[active]
            if len(todo) == 0:
                break
            # Keep the full decoder geometry, even for just one unfinished pointer.
            full = np.zeros((cap, p.h + 1, 12), np.float32)
            valid = np.zeros((cap, p.h + 1), bool)
            valid[:, -1] = True
            full[todo] = feat[active]
            valid[todo] = legal[active]
            score = net.score_card_step(
                state,
                hand,
                torch.as_tensor(full, device=device),
                j,
                torch.as_tensor(valid, device=device),
            )
            chosen = score.argmax(1)
            take = chosen != p.h
            state = net.update_card_state(state, hand, chosen, take)
            sel = chosen.cpu().numpy()[todo]
            keep = sel != p.h
            if trace is not None and track in todo:
                trace["steps"].append(score[track].cpu().tolist())
            todo = todo[keep]
            cmd[todo, 2 + j] = sel[keep]
    return p.localize(cmd)[:n].copy(), mem[:n]


@torch.inference_mode()
def fixed(net, p, prev):
    assert prev.shape[0] == p.n
    groups = defaultdict(list)
    for i, row in enumerate(counts(p)):
        groups[bucket(row)].append(i)
    commands = np.full((p.n, 7), -1, np.int32)
    memory = torch.empty_like(prev)
    for dimensions, rows in groups.items():
        for start in range(0, len(rows), BATCH):
            ix = rows[start : start + BATCH]
            q = resize(p, ix, dimensions, BATCH)
            indices = torch.as_tensor(
                ix + [ix[0]] * (BATCH - len(ix)), device=prev.device
            )
            new, m = decode(net, q, prev.index_select(0, indices), len(ix))
            commands[ix] = new
            memory[indices[: len(ix)]] = m
    return commands, memory
