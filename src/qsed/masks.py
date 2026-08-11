"""Eight-direction Sobel operator — paper Sec. 2.2, Fig. 2/3, Eq. (3)-(5).

The ground truth is Eq. (4): each direction d gives G^d as an explicit sum
of weighted neighbourhood-pixel terms p(Y+dy, X+dx). We transcribe those
terms directly (`_TERMS`, one entry per direction, straight from Eq. (4))
and derive the corresponding 5x5 mask array from them, rather than
hand-copying Eq. (3)'s printed matrices a second time -- Eq. (3)'s matrices
turn out to be typeset with rows indexed by X-offset and columns by
Y-offset (transposed relative to the Fig. 2 p(i,j) / standard image [row,
col] = [dy, dx] convention used here and in `gradient.py`); deriving masks
from Eq. (4) alone avoids re-introducing that transpose as a bug.

Every mask/array in this module uses mask[dy + 2, dx + 2] = coefficient of
p(Y + dy, X + dx), dy, dx in [-2, 2] -- i.e. `numpy.ndarray` row = Y offset,
column = X offset, matching `neqr.NEQRImage.pixels[Y, X]`.
"""

from __future__ import annotations

import numpy as np

DIRECTIONS: tuple[str, ...] = (
    "0",
    "22.5",
    "45",
    "67.5",
    "90",
    "112.5",
    "135",
    "157.5",
)

# Eq. (4), transcribed as (dy, dx, coefficient) triples, one list per direction.
_TERMS: dict[str, list[tuple[int, int, int]]] = {
    "0": [
        (-2, 1, 1), (-1, 1, 2), (0, 1, 4), (1, 1, 2), (2, 1, 1),
        (-2, -1, -1), (-1, -1, -2), (0, -1, -4), (1, -1, -2), (2, -1, -1),
    ],
    "22.5": [
        (2, 0, 1), (1, 1, 2), (-1, 1, 2), (0, 1, 4), (1, 0, 4),
        (-2, 0, -1), (1, -1, -2), (-1, -1, -2), (0, -1, -4), (-1, 0, -4),
    ],
    "45": [
        (2, -1, 1), (-1, 2, 1), (1, 1, 2), (1, 0, 4), (0, 1, 4),
        (1, -2, -1), (-2, 1, -1), (-1, -1, -2), (-1, 0, -4), (0, -1, -4),
    ],
    "67.5": [
        (0, 2, 1), (1, 1, 2), (1, -1, 2), (1, 0, 4), (0, 1, 4),
        (0, -2, -1), (-1, 1, -2), (-1, -1, -2), (-1, 0, -4), (0, -1, -4),
    ],
    "90": [
        (1, -2, 1), (1, 2, 1), (1, -1, 2), (1, 1, 2), (1, 0, 4),
        (-1, -2, -1), (-1, 2, -1), (-1, -1, -2), (-1, 1, -2), (-1, 0, -4),
    ],
    "112.5": [
        (0, -2, 1), (1, -1, 2), (1, 1, 2), (1, 0, 4), (0, -1, 4),
        (0, 2, -1), (-1, 1, -2), (-1, -1, -2), (-1, 0, -4), (0, 1, -4),
    ],
    "135": [
        (-1, -2, 1), (1, 1, 1), (1, -1, 2), (1, 0, 4), (0, -1, 4),
        (-2, -1, -1), (1, 2, -1), (-1, 1, -2), (-1, 0, -4), (0, 1, -4),
    ],
    "157.5": [
        (2, 0, 1), (1, -1, 2), (-1, -1, 2), (1, 0, 4), (0, -1, 4),
        (-2, 0, -1), (1, 1, -2), (-1, 1, -2), (-1, 0, -4), (0, 1, -4),
    ],
}


def terms(direction: str) -> list[tuple[int, int, int]]:
    """The Eq. (4) (dy, dx, coefficient) terms for one direction string."""
    if direction not in _TERMS:
        raise ValueError(f"unknown direction {direction!r}; expected one of {DIRECTIONS}")
    return _TERMS[direction]


def mask(direction: str) -> np.ndarray:
    """The 5x5 mask for `direction`, mask[dy+2, dx+2] = coefficient (Eq. 3
    up to the transpose noted in the module docstring)."""
    m = np.zeros((5, 5), dtype=np.int64)
    for dy, dx, coef in terms(direction):
        m[dy + 2, dx + 2] += coef
    return m


def all_masks() -> dict[str, np.ndarray]:
    return {d: mask(d) for d in DIRECTIONS}


def gradient_at(pixels: np.ndarray, y: int, x: int, direction: str) -> int:
    """G^d(Y, X) via the literal Eq. (4) sum, with cyclic (mod 2^n) boundary
    handling matching the CT-based neighbourhood gather of Table 1."""
    size = pixels.shape[0]
    total = 0
    for dy, dx, coef in terms(direction):
        total += coef * int(pixels[(y + dy) % size, (x + dx) % size])
    return total


def combine_gradients(magnitudes: dict[str, np.ndarray]) -> np.ndarray:
    """Eq. (5): G = max_d |G^d|, elementwise over the eight direction maps."""
    stacked = np.stack([magnitudes[d] for d in DIRECTIONS], axis=0)
    return np.max(stacked, axis=0)
