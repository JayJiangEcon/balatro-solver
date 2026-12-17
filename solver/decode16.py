"""Batched FP32 U33550 for independent hypothetical futures.
The live actor defaults to the frozen fixed decoder. No graph output is a fitted target.
"""

from collections import Counter, defaultdict
from time import perf_counter

import fixed
import numpy as np
import torch


class Runner:
    """A cache entry owns its tensors. All real lanes use the ordinary public CPU preview."""

    def __init__(self, net, p):
        self.net = net
        self.shape = tuple(p.shape)
        self.widths = tuple(p.w)
        self.size = p.n
        h = p.h
        self.host_x = torch.empty(p.f.shape, dtype=torch.float32, pin_memory=True)
        self.host_m = torch.empty(p.mask.shape, dtype=torch.bool, pin_memory=True)
        self.host_f = torch.empty(
            (p.n, h + 1, 12), dtype=torch.float32, pin_memory=True
        )
        self.host_l = torch.empty((p.n, h + 1), dtype=torch.bool, pin_memory=True)
        self.x, self.m, self.f, self.l = [
            torch.empty_like(t, device="cuda")
            for t in (self.host_x, self.host_m, self.host_f, self.host_l)
        ]
        self.prev = torch.zeros(p.n, 256, device="cuda")
        self.put(p, self.prev)
        self.l.fill_(True)
        self.f.zero_()
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.encode()
                self.pointer(0)
        torch.cuda.current_stream().wait_stream(self.stream)
        self.front = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.front, stream=self.stream):
            self.encode()
        self.pointers = []
        for step in range(5):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                picked = self.pointer(step)
            self.pointers.append((graph, picked))

    def encode(self):
        g, *rest = self.x.split(self.widths, 1)
        areas = [t.view(self.size, n, -1) for t, n in zip(rest[:5], self.shape)]
        counts, x, e, _ = rest[5:]
        ids = torch.full((self.size,), 8, device="cuda")
        ctx, ent, _, _ = self.net.encode_state(
            g, *areas, counts.long(), stake_ids=ids, extra_global=x, prev_ctx=self.prev
        )
        self.ctx = ctx
        self.hand = ent[:, : self.shape[0]]
        kind = self.net.score_type(ctx, self.m[:, :23]).argmax(1)
        objects = self.m[:, 23:].view(self.size, 23, -1)
        allowed = objects[torch.arange(self.size, device="cuda"), kind]
        has = allowed.any(1)
        slot = self.net.score_entity(
            ctx, ent, e.view(self.size, -1, 4), kind, allowed
        ).argmax(1)
        self.base = torch.stack((kind, torch.where(has, slot, -1)), 1)
        self.state = self.net.init_card_state(ctx, ent, kind, slot, has)

    def pointer(self, step):
        logits = self.net.score_card_step(self.state, self.hand, self.f, step, self.l)
        pick = logits.argmax(1)
        self.state.copy_(
            self.net.update_card_state(
                self.state, self.hand, pick, pick != self.shape[0]
            )
        )
        return pick

    def put(self, p, prev):
        # Previous output was consumed on CPU before staging tensors are reused.
        np.copyto(self.host_x.numpy(), p.f)
        np.copyto(self.host_m.numpy(), p.mask)
        self.x.copy_(self.host_x, non_blocking=True)
        self.m.copy_(self.host_m, non_blocking=True)
        self.prev.copy_(prev)

    def run(self, p, prev, n, counters):
        self.put(p, prev)
        self.front.replay()
        cmd = np.full((self.size, 7), -1, np.int32)
        cmd[:, :2] = self.base.cpu().numpy()
        todo = np.flatnonzero(np.isin(cmd[:n, 0], (0, 1, 11, 14)))
        q = p
        for step, (graph, pick) in enumerate(self.pointers):
            if len(todo) == 0:
                break
            feat, legal = q.preview(cmd, todo)
            active = legal[:, :-1].any(1)
            todo = todo[active]
            if not len(todo):
                break
            hf, hl = self.host_f.numpy(), self.host_l.numpy()
            hf.fill(0.0)
            hl.fill(False)
            hl[:, -1] = True
            hf[todo] = feat[active]
            hl[todo] = legal[active]
            counters.update(
                pointer_calls=1, pointer_live=len(todo), pointer_rows=self.size
            )
            self.f.copy_(self.host_f, non_blocking=True)
            self.l.copy_(self.host_l, non_blocking=True)
            graph.replay()
            chosen = pick.cpu().numpy()[todo]
            keep = chosen != self.shape[0]
            todo = todo[keep]
            cmd[todo, step + 2] = chosen[keep]
        # The host caller writes the result into the full recurrent tensor.
        return p.localize(cmd)[:n].copy(), self.ctx[:n].clone()


class Decode:
    def __init__(self, capacity=128):
        self.capacity = capacity
        self.cache = {}
        self.counters = Counter()

    @torch.inference_mode()
    def __call__(self, net, p, prev):
        assert p.n == len(prev)
        commands = np.full((p.n, 7), -1, np.int32)
        memory = torch.empty_like(prev)
        groups = defaultdict(list)
        for i, row in enumerate(fixed.counts(p)):
            groups[fixed.bucket(row)].append(i)
        for shape, rows in groups.items():
            cap = self.capacity
            for j in range(0, len(rows), cap):
                ix = rows[j : j + cap]
                n = len(ix)
                q = fixed.resize(p, ix, shape, cap)
                edges = torch.as_tensor(ix + [ix[0]] * (cap - n), device=prev.device)
                x = prev.index_select(0, edges)
                if prev.is_cuda and shape == fixed.NORMAL:
                    if shape not in self.cache:
                        begin = perf_counter()
                        self.cache[shape] = Runner(net, q)
                        self.counters["startup"] += perf_counter() - begin
                    assert self.cache[shape].net is net
                    acts, ctx = self.cache[shape].run(q, x, n, self.counters)
                    self.counters["live"] += n
                    self.counters["rows"] += cap
                else:
                    acts, ctx = fixed.decode(net, q, x, n)
                    self.counters["fallback"] += n
                commands[ix] = acts
                memory[edges[:n]] = ctx
        return commands, memory
