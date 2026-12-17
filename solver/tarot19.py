"""Joint targeting: evaluate a deterministic public card transformation and
every playable subset after it. The result proposes actions, it never certifies
that modeled low-score outcomes are literal guarantees in a live chance game.
"""

from itertools import combinations

import futures16 as F
from transmute16 import legal

LIMIT = {
    "c_tower": 1,
    "c_justice": 1,
    "c_chariot": 1,
    "c_lovers": 1,
    "c_magician": 2,
    "c_heirophant": 2,
    "c_empress": 2,
    "c_death": 2,
    "c_strength": 2,
    "c_moon": 3,
    "c_star": 3,
    "c_world": 3,
    "c_sun": 3,
}
