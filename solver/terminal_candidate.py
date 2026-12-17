from collections import Counter
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rule_trial as prior
from last_odds_u35 import redrawn
from late_hands_u35 import visible
from reorder_u35 import proposal


def confirm_step(p, i, cmd):
    k, slot = cmd[:2]
    if not p.legal[i, k]:
        return False
    if k in (15, 17):
        return bool(p.objects[i, k, slot + (p.h if k == 15 else 0)])
    assert k == 0
    x, m = p.bank.pointer([p.ids[i]], p.shape, [cmd])
    y = np.frombuffer(x, np.float32).reshape(p.h + 1, 12)
    mask = np.frombuffer(m, bool)
    return bool(mask[-1] and y[-1, 0] == 1.0 and y[-1, 5] > 0.5)


def play(evaluate, ds, ss):
    import play as env

    events = [[] for _ in ds]
    pending = {}
    clock = -1
    timing = Counter()
    occ = []

    def with_rescue(decks, seeds):
        old = env.decision

        def act(net, p, prev):
            nonlocal clock
            clock += 1
            base, memory = old(net, p, prev)
            new = base.copy()
            eligible = np.flatnonzero(
                (base[:, 0] == 0) & (np.rint(p.f[:, 13] * 10) == 1) & ~p.legal[:, 1]
            )
            if len(eligible):
                n, hide = visible(p, eligible)
                hint, ok = p.preview(base, eligible)
                assert ok[:, -1].all() and (hint[:, -1, 0] == 1.0).all()
                for j, index in enumerate(eligible):
                    i = int(index)
                    lane = int(p.ids[i])
                    if lane in pending or hide[j] or n[j] > 12 or hint[j, -1, 5] > 0.5:
                        continue
                    started = perf_counter()
                    first = base[i].tolist()
                    plan = proposal(p, i)
                    pivot = perf_counter()
                    if plan["reason"] == "public_mismatch":
                        raise ValueError(("public order mismatch", lane, clock))
                    detail = None
                    kind = None
                    route = None
                    if plan["plan"]:
                        assert proposal(p, i, "VISIBLE2") == plan
                        route = plan["plan"]
                        kind = "swap"
                    else:
                        detail = redrawn(p.bank, lane, first, int(n[j]))
                        if detail["reason"] == "public_mismatch":
                            raise ValueError(("public odds mismatch", lane, clock))
                        if detail["proposed"]:
                            route = [detail["other"]]
                            kind = "odds"
                    cost = perf_counter() - started
                    timing["swap"] += pivot - started
                    timing["other"] += cost - (pivot - started)
                    timing["world_actions"] += 0 if detail is None else detail["tested"]
                    timing["subsets"] += plan["subsets"]
                    timing["orders"] += plan["orders"]
                    occ.append(
                        dict(
                            lane=lane,
                            turn=clock,
                            s=cost,
                            kind=kind,
                            order=plan,
                            odds=detail,
                            old=first,
                        )
                    )
                    if route:
                        assert route[0] != first
                        pending[lane] = (kind, clock, list(route))
            for idx, lane in enumerate(p.ids):
                if lane not in pending:
                    continue
                kind, opened, route = pending[lane]
                action = route.pop(0)
                if kind == "swap":
                    assert confirm_step(p, idx, action), (lane, clock, action)
                events[lane].append(
                    dict(
                        turn=clock,
                        opened=opened,
                        rule=kind,
                        old=base[idx].tolist(),
                        new=action,
                    )
                )
                new[idx] = action
                if not route:
                    del pending[lane]
            return new, memory

        with patch.object(env, "decision", act):
            return evaluate(decks, seeds)

    result, _ = prior.intervene(with_rescue, ds, ss)
    assert not pending
    return result, events, occ, dict(timing)
