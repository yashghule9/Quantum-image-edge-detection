"""Tests for qsed.gradient — Sec. 3.2 Step 3, Eq. (9)-(12)."""

import numpy as np
import pytest

from qsed import masks
from qsed.gradient import (
    all_gradients,
    classical_gradient_component,
    gradient_component,
    gradient_magnitude,
    gradient_via_circuits,
)
from qsed.shift_window import gather_neighborhood_vectorized


@pytest.mark.parametrize("direction", masks.DIRECTIONS)
def test_vectorized_gradient_matches_formula_reference(direction):
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, size=(8, 8))
    neighborhood = gather_neighborhood_vectorized(pixels)
    signed = gradient_component(pixels, direction)

    for y in range(8):
        for x in range(8):
            neighbor_values = {offset: int(arr[y, x]) for offset, arr in neighborhood.items()}
            expected = classical_gradient_component(neighbor_values, direction)
            assert signed[y, x] == expected


def test_gradient_magnitude_eq5_and_argmax_consistency():
    rng = np.random.default_rng(4)
    pixels = rng.integers(0, 256, size=(8, 8))
    magnitudes = all_gradients(pixels)
    g, direction_index = gradient_magnitude(pixels)

    stacked = np.stack([magnitudes[d] for d in masks.DIRECTIONS], axis=0)
    assert np.array_equal(g, stacked.max(axis=0))
    assert np.array_equal(direction_index, stacked.argmax(axis=0))
    # every pixel's G equals |G^d| for its own argmax direction
    for y in range(8):
        for x in range(8):
            d = masks.DIRECTIONS[direction_index[y, x]]
            assert g[y, x] == magnitudes[d][y, x]


# ------------------------------------------------------- circuit mode (fast) ----

def test_gradient_via_circuits_small_worked_example():
    """A small hand-picked term list (2 positive + 2 negative terms,
    coefficients 1 and 2) run through the real DO/PA/AV circuits, at a
    total_width small enough (R=3) to simulate quickly, cross-checked
    against the plain Eq. (4)-style formula."""
    terms = [
        (0, 1, 1), (1, 0, 2),      # positive
        (0, -1, -1), (-1, 0, -2),  # negative
    ]
    q = 1  # neighbour pixel values in {0, 1}
    total_width = 3  # max |sum| = 1+2 = 3, fits comfortably

    rng = np.random.default_rng(5)
    for _ in range(6):
        neighbor_values = {
            (0, 1): int(rng.integers(0, 2)),
            (1, 0): int(rng.integers(0, 2)),
            (0, -1): int(rng.integers(0, 2)),
            (-1, 0): int(rng.integers(0, 2)),
        }
        got = gradient_via_circuits(terms, neighbor_values, q, total_width)
        want = abs(classical_gradient_component_for(terms, neighbor_values))
        assert got == want


def classical_gradient_component_for(terms, neighbor_values):
    return sum(coef * neighbor_values[(dy, dx)] for dy, dx, coef in terms)


# ------------------------------------------------- circuit mode (full direction) ----
#
# A genuinely full-scale demonstration -- a real direction's complete
# Eq. (4) term list (5 positive + 5 negative terms, coefficients up to 4)
# run end-to-end through real DO/PA/AV circuits -- was tried here and
# removed: even at the smallest possible pixel width (q=1), the positive
# coefficients alone sum to 10-13 depending on direction, forcing
# total_width=4, whose AV step alone needs 6*4+2=26 qubits. A 26-qubit
# Statevector is a 2^26-entry complex128 array (1 GiB) -- on this machine
# that allocation itself fails with a MemoryError, not just runs slowly.
# That is a concrete instance of the exact qubit-count wall the paper's
# own Sec. 5 conclusion cites as why quantum image processing can't yet
# run at real scale on hardware; `test_gradient_via_circuits_small_worked_example`
# above demonstrates the same DO->PA->AV composition pattern at a scale
# (total_width=3, 20 qubits for the AV step) that is actually simulable.
