"""Step 3 — gradient calculation, paper Sec. 3.2, Eq. (9)-(12), Figs. 12-16.

Two implementations are provided:

  - The vectorized path (`all_gradients`, `gradient_magnitude`) used
    everywhere else in this codebase (pipeline, baselines, benchmark): it
    applies each direction's mask (`qsed.masks`) to the whole image at
    once and is what makes running on real 512x512 images tractable.

  - `gradient_via_circuits`, a literal circuit-mode implementation of
    Eq. (10): each term p(Y+dy, X+dx) is scaled by its (power-of-two)
    coefficient with the real `ops.doubler` circuit, same-sign terms are
    accumulated with the real `ops.adder` circuit, and the two running
    totals are combined with the real `ops.absolute_value` circuit --
    exactly the DO -> PA -> ... -> AV structure Figs. 12-16 draw. Each
    step is a genuine Qiskit circuit executed via Statevector simulation;
    they are chained by passing classical integer results between
    independent circuit calls (rather than fused into one circuit)
    because a single fused circuit for a full 10-term, realistic-width
    direction needs ~around a hundred qubits once `absolute_value`'s
    internal workspace is counted, which is beyond what classical
    statevector simulation can hold -- the same qubit-count wall Sec. 5's
    conclusion cites as the reason quantum image processing can't yet run
    at real scale on hardware, and the reason the rest of this repo uses
    the vectorized path for anything larger than a toy example.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate

from qsed import masks
from qsed.ops import absolute_value as av_mod
from qsed.ops import adder
from qsed.ops import doubler as do_mod

_DOUBLINGS_FOR_COEF = {1: 0, 2: 1, 4: 2}


def classical_gradient_component(neighbor_values: dict[tuple[int, int], int], direction: str) -> int:
    """Reference (signed) G^d from Eq. (4), given a {(dy,dx): pixel value} map."""
    return sum(coef * neighbor_values[(dy, dx)] for dy, dx, coef in masks.terms(direction))


def gradient_component(pixels: np.ndarray, direction: str) -> np.ndarray:
    """Signed G^d for every pixel at once (Eq. 4), cyclic boundary."""
    return correlate(pixels.astype(np.int64), masks.mask(direction), mode="wrap")


def all_gradients(
    pixels: np.ndarray, directions: tuple[str, ...] = masks.DIRECTIONS
) -> dict[str, np.ndarray]:
    """{direction: |G^d|} for the given directions (default: all eight --
    the magnitudes feeding Eq. 5/11). A restricted `directions` subset is
    what the two-/four-direction baselines (`qsed.baselines`) use to reuse
    this same machinery."""
    return {d: np.abs(gradient_component(pixels, d)) for d in directions}


def gradient_magnitude(
    pixels: np.ndarray, directions: tuple[str, ...] = masks.DIRECTIONS
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (5)/(11)-(12): (G, direction_index) where G[Y,X] = max_d |G^d(Y,X)|
    over `directions`, and direction_index[Y,X] is the argmax direction's
    index *into the `directions` tuple itself* (not necessarily
    `qsed.masks.DIRECTIONS` -- callers using a restricted direction set
    must pass that same tuple on to `qsed.nms.non_max_suppression`).

    The paper's |N> flag (Eq. 12) marks which pixels carry a valid gradient
    value; with the cyclic (mod 2^n) boundary handling used throughout this
    implementation (matching the CT-based neighbourhood gather of Table 1),
    every pixel has a well-defined 5x5 neighbourhood, so N=1 everywhere.
    """
    magnitudes = all_gradients(pixels, directions)
    stacked = np.stack([magnitudes[d] for d in directions], axis=0)
    direction_index = np.argmax(stacked, axis=0)
    g = np.max(stacked, axis=0)
    return g, direction_index


# --------------------------------------------------------------- circuit mode ----

def gradient_via_circuits(
    terms: list[tuple[int, int, int]],
    neighbor_values: dict[tuple[int, int], int],
    q: int,
    total_width: int,
) -> int:
    """Circuit-mode |G^d| for an explicit list of (dy, dx, coef) terms
    (pass `masks.terms(direction)` for a real direction, or a smaller
    hand-picked subset for a tractable demonstration -- see the module
    docstring). `q` is the neighbour pixel bit width; `total_width` (>= q)
    must be large enough that neither running total overflows (the caller
    is responsible for sizing it: e.g. total_width >= q + ceil(log2(sum of
    same-sign coefficients)) is always safe).
    """
    pos_acc = 0
    neg_acc = 0
    for dy, dx, coef in terms:
        value = neighbor_values[(dy, dx)]
        doublings = _DOUBLINGS_FOR_COEF[abs(coef)]
        scaled = value
        width = q
        for _ in range(doublings):
            scaled = do_mod.double(scaled, width)  # real DO circuit
            width += 1
        if coef > 0:
            pos_acc = adder.add(pos_acc, scaled, total_width)  # real PA circuit
        else:
            neg_acc = adder.add(neg_acc, scaled, total_width)  # real PA circuit
    return av_mod.absolute_value(pos_acc, neg_acc, total_width)  # real AV circuit
