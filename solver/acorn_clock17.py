"""Normalize event indices, leaving every decision and UI command untouched.
The single-transition Research class reserves tick zero for initialization.
An asynchronously arriving lane must not shift audit time by one tick.
"""

from pathlib import Path

import acorn_online16 as base
from acorn_online16 import sha


class Online(base.Online):
    def choose(self, p, commands, tick):
        offset = (len(self.edits), len(self.notes))
        actual = super().choose(p, commands, tick)
        for rows, begin in zip((self.edits, self.notes), offset, strict=True):
            for record in rows[begin:]:
                assert record["t"] == tick + 1
                record["t"] = int(tick)
        return actual


def files():
    return [*base.files(), Path(__file__)]


def signature(name):
    d = base.signature(name)
    d["code"][Path(__file__).name] = sha(__file__)
    return d
