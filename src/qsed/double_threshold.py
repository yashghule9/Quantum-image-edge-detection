"""Step 5 — double threshold detection, paper Sec. 3.2 Step 5, Eq. (14),
Fig. 18.

Pixels are classified against a high threshold T_H and low threshold
T_L = T_H / 3 (the paper fixes this 1:3 ratio explicitly):
  - G >= T_H            -> strong edge point,  E_YX = "10"
  - T_L <= G < T_H       -> weak edge point,    E_YX = "01"
  - G <  T_L             -> non-edge point,     E_YX = "00"
"""

from __future__ import annotations

import numpy as np

NONE = 0  # E_YX = 00
WEAK = 1  # E_YX = 01
STRONG = 2  # E_YX = 10

_BITS = {NONE: "00", WEAK: "01", STRONG: "10"}


def low_threshold(th: float) -> float:
    """T_L = T_H / 3."""
    return th / 3


def double_threshold(g_suppressed: np.ndarray, th: float) -> np.ndarray:
    """Eq. (14): classify every (post-NMS) gradient value against T_H and
    T_L = T_H/3, returning an array of {NONE, WEAK, STRONG} codes."""
    tl = low_threshold(th)
    e = np.full(g_suppressed.shape, NONE, dtype=np.int64)
    e[g_suppressed >= tl] = WEAK
    e[g_suppressed >= th] = STRONG
    return e


def to_bits(code: int) -> str: # pragma: no cover - documentation helper
    """The paper's 2-bit E_YX encoding for a classification code."""
    return _BITS[code]
