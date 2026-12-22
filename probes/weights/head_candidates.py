"""Candidate counts and argmax retention for the output-head proxy (refmath O2)."""

import numpy as np


def candidates(scores, errors, winners):
    """Keep ties at the largest lower bound, including any winning row."""
    lower = (scores - errors).max(axis=1, keepdims=True)
    keep = scores + errors >= lower
    counts = keep.sum(axis=1)
    retained = keep[np.arange(len(scores)), winners]
    return counts, bool(retained.all())
