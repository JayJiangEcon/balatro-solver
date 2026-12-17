import time
from unittest.mock import patch

import decision as utilities
import numpy as np
import policy as decision
import terminal_candidate as strongest
from late_hands_u35 import visible


def alternate(evaluate, env, decks, seeds):
    edits = [[] for _ in decks]
    checks = []
    clock = -1

    def after_terminal(ds, ss):
        raw = env.decision

        def decide(net, p, prev):
            nonlocal clock
            clock += 1
            cmd, mem = raw(net, p, prev)
            which = np.flatnonzero(
                (cmd[:, 0] == 0)
                & ~p.legal[:, 1]
                & (np.rint(p.f[:, 13] * 10) == 2)
                & (np.rint(p.f[:, 14] * 10) == 0)
            )
            if not len(which):
                return cmd, mem
            count, hidden = visible(p, which)
            out = cmd.copy()
            for j, i in enumerate(which):
                if hidden[j] or not 1 <= count[j] <= 10:
                    continue
                lane = int(p.ids[i])
                old = cmd[i].tolist()
                start = time.perf_counter()
                proposal = decision.decide(p.bank, lane, int(count[j]), old)
                row = dict(
                    lane=lane,
                    turn=clock,
                    old=old,
                    hand=int(count[j]),
                    reason=proposal["reason"],
                    seconds=time.perf_counter() - start,
                    margin=proposal.get("margin"),
                    changed=proposal["change"],
                )
                if "screen" in proposal:
                    scores = np.asarray(proposal["screen"]["clear"]).sum(0)
                    best = proposal["best"]
                    row.update(
                        candidates=len(scores),
                        original=int(scores[0]),
                        other=int(scores[best]),
                        old_preview=proposal["preview"][0],
                        new_preview=proposal["preview"][best],
                        key=proposal["screen"]["draws"][0],
                        candidate=proposal["moves"][best],
                        subsets=sum(
                            proposal[k]["subsets"]
                            for k in ("screen", "check")
                            if k in proposal
                        ),
                    )
                if "check" in proposal:
                    row["confirm"] = proposal["check"]["clear"]
                    assert row["margin"] == int(np.diff(row["confirm"], axis=1).sum())
                if row["changed"]:
                    assert (
                        row["margin"] >= decision.THRESHOLD
                        and row["candidate"] != old
                        and row["candidate"][0] == 0
                    )
                    new = row["candidate"]
                    edits[lane].append(
                        dict(turn=clock, rule="two_hands", old=old, new=new)
                    )
                    out[i] = new
                checks.append(row)
            return out, mem

        with patch.object(env, "decision", decide):
            return evaluate(ds, ss)

    result, events, _, _ = strongest.play(after_terminal, decks, seeds)
    return result, dict(changes=edits, checks=checks, terminal=events)
