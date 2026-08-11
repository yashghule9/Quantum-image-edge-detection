"""Mean square error — paper Sec. 4.2, Eq. (16), used for Table 3."""

from __future__ import annotations

import numpy as np


def mse(q: np.ndarray, r: np.ndarray) -> float:
    """Eq. (16): MSE = (1 / 2^(2n)) * sum_{Y,X} [Q(Y,X) - R(Y,X)]^2, i.e.
    the plain mean squared pixel-wise difference between two same-size
    images Q and R."""
    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    if q.shape != r.shape:
        raise ValueError(f"shape mismatch: {q.shape} vs {r.shape}")
    return float(np.mean((q - r) ** 2))
