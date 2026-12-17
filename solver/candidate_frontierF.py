"""Locked E proposal with additional tactical checks."""

from initiative106 import Policy, setup


def recipe():
    return setup("frontierF", ["review", "value"], True)
