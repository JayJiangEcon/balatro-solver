import anchor16 as H
import numpy as np
import risk16 as K
from front import HERE, WEIGHT, read, sha

P = HERE / "params/market.json"
ACTIONS = (5, 6)
ALLOWED = (5, 8, 12, 13, 22)


def estimate_matrix(age, cash, fee, value, mem, permitted, sell, roll):
    age, cash, fee, value = [
        np.asarray(x, dtype=float) for x in (age, cash, fee, value)
    ]
    x, n = K.matrix(
        dict(
            age=age,
            cash=cash,
            fee=fee,
            win=value,
            mem=mem,
            slot=np.zeros(len(age)),
            permitted=permitted,
        ),
        "market",
    )
    v = np.log(np.maximum(0.002, value) / np.maximum(0.002, 1 - value))
    z = np.column_stack(
        [
            sell,
            roll,
            cash < fee + 6,
            roll * v,
            age * sell,
            fee * roll,
            (age >= 7) * v,
            (cash < fee + 6) * v,
            np.maximum(0, v + 2),
            np.log1p(np.clip(cash / (np.maximum(1, fee) + 4), 0, 10)),
        ]
    )
    return np.column_stack((z, x)), n + z.shape[1]


class Gate:
    def __init__(self, sig):
        d = read(P)
        assert sha(P) == sig and d["model"] == WEIGHT and d["fit"] == list(range(12))
        self.params = d["params"]

    def evaluate(self, p, ids, mem, win, proposed):
        f = p.f[ids]
        x, n = estimate_matrix(
            np.rint(8 * f[:, 10]),
            H.cash(f),
            np.rint(10 * f[:, 21]),
            win,
            mem,
            p.legal[ids][:, ALLOWED],
            p.legal[ids, 9],
            proposed == 5,
        )
        return K.predict(x, self.params)
