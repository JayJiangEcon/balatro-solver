"""CUDA-graph evaluation for synthetic world leaves. Running measurements count
live rows, padding, and synchronized host copies. Does not patch the real actor."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import futures16
import numpy as np
import strategy16
import torch


class EndNet:
    def __init__(self, net, packed):
        self.net = net
        self.shape = packed.shape
        self.widths = packed.w
        self.size = packed.n
        self.cpu = torch.empty_like(torch.as_tensor(packed.f), pin_memory=True)
        self.x = torch.empty_like(self.cpu, device="cuda")
        self.prev = torch.zeros(self.size, 256, device="cuda")
        self.x.copy_(torch.as_tensor(packed.f, device="cuda"))
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.compute()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.compute()

    def compute(self):
        g, *rest = self.x.split(self.widths, 1)
        areas = [v.view(self.size, w, -1) for v, w in zip(rest[:5], self.shape)]
        counts, x, _, _ = rest[5:]
        stake = torch.full((self.size,), 8, device="cuda")
        ctx, _, _, _ = self.net.encode_state(
            g,
            *areas,
            counts.long(),
            stake_ids=stake,
            extra_global=x,
            prev_ctx=self.prev,
        )
        self.win = self.net.predict_win_prob(ctx)

    def score(self, q, prev):
        np.copyto(self.cpu.numpy(), q.f)
        self.x.copy_(self.cpu, non_blocking=True)
        self.prev.copy_(prev)
        self.graph.replay()
        return self.win.cpu().numpy()


class Reader:
    def __init__(self, cap):
        self.cap = cap
        self.cache = {}
        self.notes = Counter()
        self.fallback = futures16.value

    @torch.inference_mode()
    def __call__(self, net, bank, ids, prev):
        import fixed
        from positions import Packed

        if not prev.is_cuda:
            return self.fallback(net, bank, ids, prev)
        p = Packed(bank, ids)
        assert len(ids) == p.n
        vals = np.empty(p.n, dtype=np.float32)
        good = np.all(fixed.counts(p) <= np.array(fixed.NORMAL), axis=1)
        if not good.all():
            js = np.flatnonzero(~good)
            self.notes["fallback"] += len(js)
            vals[js] = self.fallback(net, bank, [ids[i] for i in js], prev[js])
        rows = np.flatnonzero(good)
        cap = self.cap
        for j in range(0, len(rows), cap):
            js = rows[j : j + cap]
            q = fixed.resize(p, js, fixed.NORMAL, cap)
            m = prev[js.tolist() + [int(js[0])] * (cap - len(js))]
            if cap not in self.cache:
                start = perf_counter()
                self.cache[cap] = EndNet(net, q)
                self.notes["startup"] += perf_counter() - start
            self.notes["rows"] += cap
            self.notes["live"] += len(js)
            vals[js] = self.cache[cap].score(q, m)[: len(js)]
        assert np.isfinite(vals).all()
        return vals

    @contextmanager
    def activate(self):
        with (
            patch.object(futures16, "value", self),
            patch.object(strategy16, "value", self),
        ):
            yield self


class Accelerated:
    """Under a single evaluation session share the warm synthetic runtime.
    The live actor and its 128-row geometry are owned by the paired runner."""

    def __init__(self, spec, shared, policy):
        from decode16 import Decode

        key = (spec.micro_batch, spec.leaf_batch)
        if not hasattr(shared, "_accelerated"):
            shared._accelerated = {}
        if key not in shared._accelerated:
            shared._accelerated[key] = Decode(key[0]), Reader(key[1])
        self.dec, self.read = shared._accelerated[key]
        self.policy = policy(spec, self.dec)
        self.elapsed = 0.0
        self.before = dict(self.dec.counters)
        self.initial = dict(self.read.notes)

    def choose(self, net, p, prev, mem, cmd, tick):
        start = perf_counter()
        with self.read.activate():
            y = self.policy.choose(net, p, prev, mem, cmd, tick)
        self.elapsed += perf_counter() - start
        return y

    def report(self):
        r = self.policy.report()
        r.update(
            leaf={k: v - self.initial.get(k, 0) for k, v in self.read.notes.items()},
            speed={k: v - self.before.get(k, 0) for k, v in self.dec.counters.items()},
            active_wall=self.elapsed,
        )
        return r


def bind(spec, label, micro=64, leaf=64):
    spec.name = label

    spec.micro_batch = micro
    spec.leaf_batch = leaf
    return spec
