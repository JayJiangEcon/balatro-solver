import numpy as np
from late_hands_u35 import subsets


def score(bank, shape, rows, commands):
    a, b = bank.pointer(rows, shape, commands)
    return (
        np.frombuffer(a, np.float32).reshape(-1, shape[0] + 1, 12)[:, -1],
        np.frombuffer(b, bool).reshape(-1, shape[0] + 1)[:, -1],
    )
