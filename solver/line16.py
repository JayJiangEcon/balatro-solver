import numpy as np
from plays16 import features, number, play


def basic(p, i, cmd, tab, plan):
    levels, price, s, hand, up, means, worth = features(p, i, tab)
    n = number(p, i)
    original = int(
        np.flatnonzero(tab[:, 0] == sum(1 << int(x) for x in cmd[2:] if x >= 0))[0]
    )
    best = int(np.argmax(s))
    before = float(s[original]) if cmd[0] == 0 else 0.0
    peak = float(s[best])
    top = int(np.argmax(levels))
    has = bool(np.any((hand == top) & (tab[:, 4] < 0.5)))
    is_top = cmd[0] == 0 and hand[original] == top
    left = int(round(p.f[i, 13] * 10))
    discs = int(round(p.f[i, 14] * 10))
    log = dict(
        left=left,
        discards=discs,
        cmd=int(cmd[0]),
        shown=int(hand[original]),
        family=int(hand[best]),
        focus=top,
        selected=before,
        maxscore=peak,
        can_use=has,
        used=bool(is_top),
        cover=before < 1 <= peak,
        big=before + 0.35 < peak,
        kind="stay",
    )
    if plan == "greedy" or before >= 1:
        return cmd, log
    if peak >= 1:
        log["kind"] = "finish"
        return play(tab, n, best), log
    if plan == "finish":
        return cmd, log
    assert plan in ("hold", "pace")
    if plan == "pace":
        if peak >= 1.0 / max(1, left) or not p.legal[i, 1]:
            log["kind"] = "play"
            return play(tab, n, best), log
        return cmd, log
    # This simple ablation deliberately ignores growth and investment. Its
    # objective is to test which late-blind errors are mechanically recoverable.
    if not p.legal[i, 1] or peak * left >= 1.0:
        if left >= 2 and peak * left < 1.2:
            extra = np.minimum(up / max(up.max(), 1.0), 1.0)
            joint = s + 0.13 * (extra - extra[best]) / max(1, left)
            best = int(joint.argmax())
        log["kind"] = "play"
        return play(tab, n, best), log
    retain = 0.73 * up / max(1.0, up.max()) + 0.27 * means / max(1.0, means.max())
    chosen = int(np.argmax(retain))
    log["kind"] = "draw"
    return play(tab, n, chosen, 1), log
