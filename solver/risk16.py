import numpy as np
from budget import sigmoid
from front import HERE, read, sha


def model_path(phase):
    if phase != "combat":
        raise ValueError(phase)
    return HERE / "params/combat.json"


def cols(u, phase):
    age = u["age"] / 8
    cash = u["cash"]
    prob = np.clip(u["win"], 0.00001, 0.99999)
    v = np.log(prob / (1 - prob))
    slot = u["slot"]
    features = [
        age,
        age * age,
        age > 0.9,
        slot == 0,
        slot == 1,
        slot == 2,
        cash / 25,
        np.arcsinh(cash / 7),
        cash < 10,
        cash > 24,
        (cash > 24) * (age > 0.9),
        prob,
        prob * age,
        v,
        v * age,
        np.maximum(v, 0),
        np.minimum(v, 0),
        np.maximum(v - 3, 0),
    ]
    if phase == "market":
        fee = u["fee"]
        features.extend(
            [fee / 6, cash < fee + 5, np.log1p(np.maximum(fee - 5, 0)), u["permitted"]]
        )
    else:
        h = u["hands"]
        d = u["discards"]
        p = u["progress"]
        features.extend(
            [
                h,
                h**2,
                d,
                d**2,
                u["played"],
                u["discarded"],
                p,
                p**2,
                1 / h,
                (1 - p) / h,
                (1 - p) / (h + d),
                v / h,
                prob / h,
                d / h,
                v * d,
                h == 1,
                h == 2,
                h == 3,
                d == 0,
                d == 1,
                p == 0,
            ]
        )
    return np.column_stack(features).astype(np.float64)


def matrix(u, phase):
    a = cols(u, phase)
    return np.column_stack((a, u["mem"])), a.shape[1]


def predict(x, params):
    return sigmoid(x @ np.asarray(params["w"]) + params["b"])


class Judge:
    def __init__(self, phase, k=None):
        assert phase in ("market", "combat")
        self.phase = phase
        fam = read(model_path(phase))
        assert fam["phase"] == phase and fam["blocks"] == 12 and k is None
        assert (
            sha(model_path(phase))
            == "fc073a37740c76df6a78b7be37f4970487bffccdd318a0b8c6355ec84b676511"
        )
        self.params = fam["full"]
        self.cutoffs = fam["thresholds"]

    def score(self, p, rows, prob, memory):
        from anchor16 import cash

        x = p.f[rows]
        u = dict(
            age=np.rint(x[:, 10] * 8),
            cash=cash(x),
            slot=x[:, 130:133].argmax(1),
            win=prob,
            mem=memory,
        )
        if self.phase == "market":
            u.update(
                fee=np.rint(x[:, 21] * 10),
                permitted=p.legal[rows][:, [5, 8, 12, 13, 22]],
            )
        else:
            u.update(
                hands=np.rint(x[:, 13] * 10),
                discards=np.rint(x[:, 14] * 10),
                played=np.rint(x[:, 133] * 10),
                discarded=np.rint(x[:, 134] * 10),
                progress=x[:, 20] * 10,
            )
        return predict(matrix(u, self.phase)[0], self.params)
