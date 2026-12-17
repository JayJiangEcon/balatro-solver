"""Two value comparisons for purchases that can be simulated on the
current shelf. First compare both states while *still in the shop*, then
both states after the same exit. Check two fresh public completions agree.
No sampling of a hidden shelf is used for this pass.
"""

from collections import defaultdict

import futures16 as F
import numpy as np
import torch
from replace16 import listing, purchasable
from terminal_shop17 import visible_key


def identity(v, choice):
    a, j = choice
    if j >= 0:
        return dict(
            kind="exchange",
            receive=v["shop"]["jokers"][j]["key"],
            give=v["jokers"][a[1]]["key"],
        )
    if a[0] == 6:
        return dict(kind="leave")
    if a[0] == 12:
        return dict(kind="voucher", receive=v["shop"]["vouchers"][a[1]]["key"])
    return dict(
        kind="buy" if a[0] == 8 else "use", receive=v["shop"]["jokers"][a[1]]["key"]
    )


@torch.inference_mode()
def encode(net, p, ctx):
    import fixed

    # Model state function, no call to the policy decoder. Preserve per-seat
    # shape independence when comparing unequal inventories. Use the same
    # geometry as the control on GPU and an unpadded batch size on CPU.
    groups = defaultdict(list)
    for i, row in enumerate(fixed.counts(p)):
        groups[fixed.bucket(row)].append(i)
    encoded = torch.empty_like(ctx)
    pred = np.empty(p.n, float)
    for shape, indices in groups.items():
        for at in range(0, len(indices), 128):
            ix = indices[at : at + 128]
            n = len(ix)
            capacity = n if ctx.device.type == "cpu" else 128
            q = fixed.resize(p, ix, shape, capacity)
            a, b, *_ = F.forward(net, q, ctx[ix + [ix[0]] * (capacity - n)])
            encoded[ix] = a[:n]
            pred[ix] = b[:n].cpu().numpy()
    assert np.isfinite(pred).all() and np.min(pred) >= 0 and np.max(pred) <= 1
    return encoded, pred


def twin(p):
    # Each candidate appears twice, on adjacent lanes. Only compare visible
    # tensors and masks. The engine's internal state must remain private.
    assert not p.n % 2
    return (p.f[::2] == p.f[1::2]).all(1) & (p.mask[::2] == p.mask[1::2]).all(1)


@torch.inference_mode()
def compare(net, p, mem, menus, counter):
    from positions import Packed

    rows = list(menus)
    if not rows:
        return {}
    clones, ok, keys = F.fork(p, rows, "VALUEBUY19", 2)
    counter["projection"] += int((~ok).sum())
    paths = []
    root = []
    controls = []
    slices = {}
    for ix in np.flatnonzero(ok):
        i = rows[ix]
        low = len(paths)
        paths += menus[i]
        root.extend([i] * len(menus[i]))
        controls.extend([ix] * len(menus[i]))
        slices[int(i)] = slice(low, len(paths))
    if not paths:
        return {}
    count = len(paths)
    counter["evaluations"] += count
    bank = clones.copy(
        (2 * np.array(controls)[:, None] + np.array([0, 1])).flatten().tolist()
    )
    ids = np.arange(2 * count)
    owner = np.array(root).repeat(2)
    ctx = mem[owner].clone()
    before = net.predict_win_prob(ctx).cpu().numpy().astype(float)
    action = np.array([a for a, b in paths], np.int32).repeat(2, axis=0)
    second = np.array([b for a, b in paths], int).repeat(2)
    baseline = action[:, 0] == 6
    variants = ids[~baseline]
    stage = bank.step(variants.tolist(), action[variants].tolist())
    if any(q[4] for q in stage):
        counter["unusual_terminal"] += 1
        return {}
    good = np.ones(count, bool)
    trade = ids[second >= 0]
    if len(trade):
        sale = Packed(bank, trade)
        good[trade[::2] // 2] &= twin(sale)
        after, _ = encode(net, sale, ctx[trade])
        ctx[trade] = after
        follows = []
        for k, j in enumerate(trade):
            if purchasable(sale, k, second[j]):
                follows.append(int(j))
            else:
                good[j // 2] = False
        if follows:
            res = bank.step(follows, [[8, int(second[j])] + [-1] * 5 for j in follows])
            assert not any(st[4] for st in res)
    current = Packed(bank, ids)
    good &= twin(current)
    baseline_values = before.copy()
    if not current.legal[:, 6].all():
        counter["nonshop"] += 1
        return {}
    post = Packed(bank, variants)
    states, preds = encode(net, post, ctx[variants])
    baseline_values[variants] = preds
    ctx[variants] = states
    res = bank.step(ids.tolist(), [[6] + [-1] * 6] * (2 * count))
    if any(q[4] for q in res):
        counter["unusual_exit"] += 1
        return {}
    exit_pack = Packed(bank, ids)
    good &= twin(exit_pack)
    _, next_values = encode(net, exit_pack, ctx)
    good &= np.abs(baseline_values[::2] - baseline_values[1::2]) <= 2.0e-6
    good &= np.abs(next_values[::2] - next_values[1::2]) <= 2.0e-6
    counter["varied"] += int((~good).sum())
    values = baseline_values.reshape(-1, 2).mean(1)
    future = next_values.reshape(-1, 2).mean(1)
    out = {}
    for key, i in zip(keys, rows, strict=True):
        if i not in slices:
            continue
        sl = slices[i]
        safe = good[sl]
        if not safe[0] or not safe[1:].any():
            continue
        out[i] = dict(
            key=key, allowed=safe, at_shelf=values[sl], on_departure=future[sl]
        )
    return out


def bounded(net, p, mem, menus, stats):
    n = 0
    batch = {}
    results = {}
    for i, menu in menus.items():
        if n + len(menu) > 180 and batch:
            results.update(compare(net, p, mem, batch, stats))
            n = 0
            batch = {}
        n += len(menu)
        batch[i] = menu
    if batch:
        results.update(compare(net, p, mem, batch, stats))
    return results
