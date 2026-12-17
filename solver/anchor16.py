import numpy as np


def cash(x):
    return (np.rint(np.sign(x[:, 12]) * (np.exp2(np.abs(x[:, 12])) - 1))).astype(
        np.int64
    )
