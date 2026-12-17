import json

import numpy as np


class Guard:
    def __init__(self, bank):
        self.bank = bank
        self.locked = []

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def step(self, ids, commands):
        result = self.bank.step(ids, commands)
        # Reorders 1 and 2 cannot exhaust otherwise permitted free actions.
        pack = [
            i for i, s in enumerate(result) if s[0] == 4 and not s[4] and s[5] in (0, 3)
        ]
        if not pack:
            return result
        selected = [ids[i] for i in pack]
        _, _, m = self.bank.observe(selected)
        ok = np.frombuffer(m, bool).reshape(len(pack), -1)[:, :23].any(axis=1)
        for item in np.flatnonzero(~ok):
            i = pack[item]
            lane = int(ids[i])
            v = json.loads(self.bank.views([lane])[0])
            if (
                v["phase"] != "pack_opening"
                or v["hand"]
                or v["pack"]["kind"] not in ("Spectral", "Arcana")
            ):
                raise ValueError("unidentified empty mask")
            # This private stop flag only removes this seat from the live
            # loop. The underlying simulator's status and hash remain intact.
            s = result[i]
            assert not s[3] and not s[4]
            result[i] = (*s[:4], True, s[5])
            self.locked.append(lane)
        return result
