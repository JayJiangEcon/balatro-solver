from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from front import stop


def evaluate_candidate(context, env, ds, ss, evaluate, panel, model, rule, greedy):
    events = []
    clock = -1

    def run_after(decks, seeds):
        prior = env.decision

        @torch.inference_mode()
        def player(net, p, prev):
            nonlocal clock
            clock += 1
            if clock % 24 == 0:
                stop()
            baseline, mem = prior(net, p, prev)
            a = rule.choose(net, p, prev, mem, baseline.copy(), clock)
            assert a.shape == baseline.shape == (p.n, 7)
            changed = np.flatnonzero((a != baseline).any(1))
            for i in changed:
                events.append(
                    dict(
                        i=p.ids[i], t=clock, old=baseline[i].tolist(), new=a[i].tolist()
                    )
                )
            return a, mem

        with patch.object(env, "decision", player):
            return evaluate(decks, seeds)

    with patch.object(env, "decision", greedy) if greedy is not None else nullcontext():
        result, _ = panel.alternate(run_after, env, ds, ss)
    return result, events
