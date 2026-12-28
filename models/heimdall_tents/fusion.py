"""Reference probability fusion for the alignment and averaging tests."""

import numpy as np


def combine_probabilities(original, transfer):
    """Average aligned native tent probabilities without threshold tuning."""
    a, b = np.asarray(original), np.asarray(transfer)
    if a.shape != b.shape or a.ndim not in (2, 3) or a.shape[-2:] != (256, 256):
        raise ValueError("Both native probability grids must align at 256 x 256")
    for p in (a, b):
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Probabilities must be finite and within [0,1]")
    return (a.astype(np.float64) + b.astype(np.float64)) / 2
