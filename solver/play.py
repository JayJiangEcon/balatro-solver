"""Public U33550 controller and batch harness. See solve.py for command-line use."""

import importlib
import importlib.util
import sys
from unittest.mock import patch

import grid16
import numpy as np
import panel
import torch
import trial16
from blocked_pack import Guard
from decode16 import Decode
from front import RUNTIME, WEIGHT, native, sha, stop
from positions import Packed

# The terminal and two-hand wrappers intercept this callback only for the
# lifetime of one evaluation. Run separate evaluations in separate processes.
decision = None
POLICIES = {
    "B": "fusionB",
    "D": "fusionD",
    "D-finish": "completeD",
    "E": "fusionE",
    "E-review": "reviewE",
    "F": "frontierF",
    "G": "strategyG",
}


def load_model(device):
    folder = RUNTIME / "model"
    source = folder / "balatro_v4_model.py"
    ckpt = folder / "model_ema.pt"
    if not ckpt.is_file() or not source.is_file():
        raise FileNotFoundError("Run prepare.py first. See README.md.")
    if (
        sha(source)
        != "53552f7a4a898afca27a827822f5da798dc6b21ac6534267120c76bf95196f56"
        or sha(ckpt) != WEIGHT
    ):
        raise ValueError("Unexpected external model version")
    spec = importlib.util.spec_from_file_location("balatro_v4_model", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    net = module.BalatroV4PointerNet()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net.requires_grad_(False).eval().to(device)


def episode(net, bank, device, smoke):
    n = len(bank.status())
    ids = np.arange(n)
    memory = torch.zeros(n, 256, device=device)
    moves = [[] for _ in ids]
    for _ in range(1 if smoke else 2000):
        if not len(ids):
            break
        stop()
        packet = Packed(bank, ids)
        commands, memory = decision(net, packet, memory)
        assert (
            commands.shape == (len(ids), 7)
            and packet.legal[np.arange(len(ids)), commands[:, 0]].all()
        )
        actions = commands.tolist()
        outcomes = bank.step(ids.tolist(), actions)
        for lane, act in zip(ids, actions, strict=True):
            moves[lane].append(act)
        assert all(row[5] <= 3 for row in outcomes)
        keep = np.array([not row[4] for row in outcomes], dtype=bool)
        ids = ids[keep]
        memory = memory[keep]
    if len(ids) and not smoke:
        raise RuntimeError("Action limit reached. Do not count an incomplete batch.")
    return moves


@torch.no_grad()
def run(policy, decks, seed, device="cpu", smoke=False):
    stop()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = load_model(device)
    engine = native("core")
    assert (
        engine.actions == 3
        and engine.engine == "8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975"
    )
    # Only the environment sees these assignment keys. The actor receives
    # a batch of public observations and its own previous recurrent states.
    n = len(decks)
    seeds = [seed] * n
    bank = Guard(engine.Batch(decks, seeds))

    def launch(placeholders, unused):
        assert placeholders == unused == [None] * n
        return episode(net, bank, device, smoke)

    env = sys.modules[__name__]
    args = ([None] * n, [None] * n)
    with grid16.activate(), patch.object(env, "decision", Decode(128)):
        if policy == "raw":
            moves = launch(*args)
        elif policy == "two":
            moves, _ = panel.alternate(launch, env, *args)
        else:
            module = importlib.import_module("candidate_" + POLICIES[policy])
            agent = module.Policy(module.recipe(), Decode(256))
            moves, _ = trial16.evaluate_candidate(
                None, env, *args, launch, panel, net, agent, None
            )
            if not smoke:
                agent.report()
    # This is a same-engine replay. The historical study additionally used
    # a separate reference build and checked the corresponding end states.
    check = engine.Batch(decks, seeds)
    replay = check.replay(moves)
    assert check.hashes(list(range(n))) == bank.hashes(list(range(n)))
    if smoke:
        return {
            "policy": policy,
            "check": "first command and state hash",
            "commands": [x[0] for x in moves],
        }
    if bank.locked:
        raise RuntimeError("Non-advancing pack. Keep separate from ordinary losses.")
    assert all(row[4] for row in replay)
    wins = sum(int(row[3]) for row in replay)
    return {
        "policy": policy,
        "stake": 8,
        "wins": wins,
        "games": n,
        "win_rate": wins / n,
        "results": [
            dict(deck=deck, won=bool(row[3]), ante=row[1], actions=len(tape))
            for deck, row, tape in zip(decks, replay, moves, strict=True)
        ],
    }
