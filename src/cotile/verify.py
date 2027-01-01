"""Strict byte-for-byte equality verification (preserves NaN payloads, -0.0, ±Inf, subnormals)."""
from __future__ import annotations

import numpy as np


def bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True iff arrays `a` and `b` have identical shape, dtype itemsize, and raw bytes."""
    aa = np.ascontiguousarray(a)
    bb = np.ascontiguousarray(b)
    if aa.shape != bb.shape or aa.dtype != bb.dtype:
        return False
    if aa.nbytes == 0:
        return True
    return np.array_equal(aa.view(np.uint8), bb.view(np.uint8))
