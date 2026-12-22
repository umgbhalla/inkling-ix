"""Integer statistics for the weight entropy probe."""

import numpy as np


def bf16_histograms(words):
    """Marginalize the sign and mantissa bins of the joint BF16 histogram."""
    joint = np.bincount(words, minlength=65536)
    # A raw word indexes [sign, exponent, mantissa] in that order.
    exponents = joint.reshape(2, 256, 128).sum(axis=(0, 2))
    return exponents, joint
