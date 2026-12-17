from copy import copy
from unittest.mock import patch

import numpy as np
import torch
from opportunities import inspect


def intervene(evaluate, ds, ss):
    import play as env
    from all_finish import preview

    raw = env.decision
    events = [[] for _ in ds]
    step = -1

    def act(net, p, prev):
        nonlocal step
        step += 1
        cmd, mem = raw(net, p, prev)
        changes = {}
        for i in np.flatnonzero((cmd[:, 0] == 0) & (np.rint(p.f[:, 13] * 10) == 1)):
            i = int(i)
            lane = int(p.ids[i])
            # Isolate this public row without changing the original padded dimensions.
            q = copy(p)
            q.f = p.f[i : i + 1]
            q.legal = p.legal[i : i + 1]
            q.ids = [lane]
            q.n = 1

            def check(bank, shape, unused, count, selected):
                return preview(bank, shape, lane, count, selected)

            ans = inspect(p.bank, q, cmd[i].tolist(), check)
            if not ans or ans["kind"] not in ("alternative", "can_discard"):
                continue
            changes[i] = (ans, cmd[i].tolist())
        discards = [i for i, (v, _) in changes.items() if v["kind"] == "can_discard"]
        if discards:
            cond = copy(p)
            cond.mask = p.mask.copy()
            assert p.legal[discards, 1].all()
            cond.mask[discards, :23] = False
            cond.mask[discards, 1] = True
            alt, ctx = raw(net, cond, prev)
            assert torch.equal(ctx, mem) and np.all(alt[discards, 0] == 1)
            cmd[discards] = alt[discards]
        for i, (v, old) in changes.items():
            if v["kind"] == "alternative":
                cmd[i] = v["other"]
            new = cmd[i].tolist()
            assert old != new
            events[int(p.ids[i])].append(
                dict(turn=step, rule=v["kind"], old=old, new=new)
            )
        return cmd, mem

    with patch.object(env, "decision", act):
        result = evaluate(ds, ss)
    return result, events
