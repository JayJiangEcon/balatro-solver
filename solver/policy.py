"""Two hands left without a discard. Shortlist legal plays which preserve
different parts of the hand, then compare both hands under new public worlds.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
from decision import score, subsets

SCREEN = 16
CONFIRM = 32
THRESHOLD = 4
HOLD = 64


def choices(bank, lane, n, original):
    shape, x, m = bank.observe([lane])
    assert 1 <= n <= 10 and n == shape[0]
    actions = subsets(n)
    f, ok = score(bank, shape, [lane] * len(actions), actions.tolist())
    valid = ok & (f[:, 0] == 1.0)
    if not valid.any() or (f[valid, 5] > 0.5).any():
        return None
    current = np.flatnonzero(valid & (actions == original).all(1))
    assert len(current) == 1
    initial = int(current[0])
    keep = [initial]

    def best(v):
        candidates = np.flatnonzero(v & valid)
        if not len(candidates):
            return
        high = int(candidates[np.argmax(f[candidates, 1])])
        if high not in keep:
            keep.append(high)

    best(valid)
    selected = actions[:, 2:]
    for k in range(1, 6):
        best((selected >= 0).sum(1) == k)
    for slot in range(n):
        # Force one membership decision to change. This may retain a card that
        # has high future value, or remove a card the original play leaves behind.
        included = (selected == slot).any(1)
        best(included != included[initial])
    return shape, x, m, actions[keep].tolist(), f[keep, 4].tolist()


def sample(bank, lane, root, moves, phase, num):
    shape, x, m = root[:3]
    key = hashlib.sha256(b"TWO1" + x + m).hexdigest()[:18].upper()
    draws = [f"TWO1{phase}{key}{i:03d}" for i in range(num)]
    ids = list(range(num))
    worlds = bank.fork([lane] * num, draws)
    if worlds.observe(ids) != (shape, x * num, m * num):
        return None
    before = worlds.hashes(ids)
    assert len(set(before)) == num
    width = len(moves)
    size = num * width
    games = worlds.copy(np.repeat(ids, width).tolist())
    allrows = list(range(size))
    after = games.step(allrows, moves * num)
    won = np.asarray([int(s[0] == 2 or s[3]) for s in after], np.int8)
    pending = [i for i, s in enumerate(after) if not won[i] and not s[4]]
    if any(after[i][0] != 1 for i in pending):
        return None
    commands = [None] * size
    tested = 0
    if pending:
        dims, features, mask = games.observe(pending)
        h = dims[0]
        nb = len(pending)
        if h > 10:
            return None
        f = np.frombuffer(features, np.float32).reshape(nb, -1)
        off = 235 + sum(a * b for a, b in zip(dims, [15, 19, 7, 9, 15]))
        counts = f[:, off : off + 2].astype(int)
        hands = f[:, 235 : 235 + 15 * h].reshape(nb, h, 15)
        jk = f[:, 235 + 15 * h : 235 + 15 * h + 19 * dims[1]].reshape(nb, dims[1], 19)
        if ((hands[:, :, 7] > 0.5) & (np.arange(h) < counts[:, 0, None])).any():
            return None
        if ((jk[:, :, 0] == 0) & (np.arange(dims[1]) < counts[:, 1, None])).any():
            return None
        if not (np.rint(f[:, 13] * 10) == 1).all():
            return None
        if not (counts[:, 0] >= 1).all():
            return None
        # Batch positions of different lengths separately, retaining the engine's
        # padded shape, so no pointer is ever asked to select a non-existent card.
        for count in np.unique(counts[:, 0]):
            pool = np.array(pending)[counts[:, 0] == count].tolist()
            body = subsets(int(count))
            step = max(1, 8192 // len(body))
            for start in range(0, len(pool), step):
                group = pool[start : start + step]
                vals, legal = score(
                    games,
                    dims,
                    np.repeat(group, len(body)).tolist(),
                    np.tile(body, (len(group), 1)).tolist(),
                )
                valid = (legal & (vals[:, 0] == 1.0)).reshape(len(group), -1)
                if not valid.any(1).all():
                    return None
                tested += int(valid.sum())
                cover = valid & (vals[:, 5] > 0.5).reshape(valid.shape)
                active = np.where(cover.any(1, keepdims=True), cover, valid)
                which = np.where(
                    active, vals[:, 1].reshape(valid.shape), -np.inf
                ).argmax(1)
                for i, a in zip(group, body[which].tolist(), strict=True):
                    commands[i] = a
        final = games.step(pending, [commands[i] for i in pending])
        for i, s in zip(pending, final, strict=True):
            if not (s[4] or s[0] == 2 or s[3]):
                return None
            won[i] = int(s[0] == 2 or s[3])
    return dict(
        draws=draws,
        initial=before,
        plays=commands,
        clear=won.reshape(num, width).tolist(),
        subsets=tested,
        end=games.hashes(allrows),
    )


def decide(bank, lane, n, cmd):
    root = choices(bank, lane, n, cmd)
    if root is None:
        return dict(change=False, reason="covered_or_no_play")
    moves = root[3]
    if len(moves) == 1:
        return dict(change=False, reason="unique")
    a = sample(bank, lane, root, moves, "A", SCREEN)
    if a is None:
        return dict(change=False, reason="unavailable_A")
    best = int(np.array(a["clear"]).sum(0).argmax())
    result = dict(
        change=False,
        reason="no_advantage",
        screen=a,
        moves=moves,
        best=best,
        preview=root[4],
    )
    if best == 0:
        return result
    b = sample(bank, lane, root, [moves[0], moves[best]], "B", CONFIRM)
    if b is None:
        result.update(reason="unavailable_B")
        return result
    delta = sum(y - x for x, y in b["clear"])
    result.update(
        change=delta >= THRESHOLD,
        margin=delta,
        check=b,
        reason="improve" if delta >= THRESHOLD else "unclear",
    )
    return result
