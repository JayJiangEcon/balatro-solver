"""Standalone screen of the 48-pair rule on top of the exact E player."""

from initiative106 import Early, Policy, setup


def recipe():
    return setup("reviewE", ("review",), False)
