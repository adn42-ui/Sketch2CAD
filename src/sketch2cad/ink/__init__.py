"""Ink classification: deciding what each stroke in the ink mask is.

``classes`` holds the ``InkClasses`` contract and ``TextBox``; ``classical`` holds the component
heuristics (including the annotation/part separation); an ML classifier will live beside it.
"""

from .classes import BACKGROUND, BEND, CUT, DIMENSION, OTHER, TEXT, InkClasses, TextBox  # noqa: F401
