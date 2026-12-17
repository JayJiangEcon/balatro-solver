import numpy as np
import torch


class Packed:
    def __init__(self, bank, ids):
        self.ids = list(map(int, ids))
        self.bank = bank
        shape, x, m = bank.observe(self.ids)
        self.shape = shape
        n = len(ids)
        self.n = n
        self.e = e = sum(shape)
        self.h = shape[0]
        self.f = np.frombuffer(x, np.float32).reshape(n, -1).copy()
        self.mask = np.frombuffer(m, bool).reshape(n, -1).copy()
        self.meta = self.f[:, -3:].astype(int)
        self.w = (
            [235]
            + [u * v for u, v in zip(shape, (15, 19, 7, 9, 15))]
            + [5, 116, 4 * e, 3]
        )
        if sum(self.w) != self.f.shape[1] or not np.isfinite(self.f).all():
            raise ValueError("layout or nonfinite obs")
        self.legal = self.mask[:, :23]
        if not self.legal.any(1).all():
            raise ValueError("no choice")
        self.objects = self.mask[:, 23:].reshape(n, 23, e)

    def tensors(self, device):
        g, *rest = torch.as_tensor(self.f, device=device).split(self.w, 1)
        cards = [
            row.reshape(self.n, u, v)
            for row, u, v in zip(rest[:5], self.shape, (15, 19, 7, 9, 15))
        ]
        c, x, e, _ = rest[5:]
        masks = torch.as_tensor(self.mask, device=device)
        return (
            g,
            cards,
            c.long(),
            x,
            e.reshape(self.n, self.e, 4),
            masks[:, :23],
            masks[:, 23:].view(self.n, 23, self.e),
        )

    def preview(self, commands, idx):
        pv, mask = self.bank.pointer(
            [self.ids[j] for j in idx], self.shape, commands[idx].tolist()
        )
        return (
            np.frombuffer(pv, np.float32).reshape(len(idx), self.h + 1, 12),
            np.frombuffer(mask, bool).reshape(len(idx), self.h + 1),
        )

    def localize(self, cmd):
        k = cmd[:, 0]
        offset = np.cumsum([0] + self.shape)
        obj = cmd[:, 1] >= 0
        base = np.zeros(23, int)
        for group, area in [
            ([9, 15, 16], 1),
            ([10, 11], 2),
            ([8, 12, 13, 22], 3),
            ([14], 4),
        ]:
            base[group] = offset[area]
        mapped = cmd.copy()
        mapped[obj, 1] -= base[k[obj]]
        mapped[:, 1] -= self.meta[:, 0] * np.isin(k, [12, 13]) + self.meta[:, 1] * (
            k == 13
        )
        if (mapped[obj, 1] < 0).any():
            raise ValueError("negative entity")
        mapped[:, 2:] = np.sort(np.where(cmd[:, 2:] >= 0, cmd[:, 2:], 100), axis=1)
        mapped[mapped == 100] = -1
        return mapped
