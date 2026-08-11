"""Tests for qsed.masks — Sec. 2.2, Eq. (3)-(5)."""

import numpy as np
import pytest
from scipy.ndimage import correlate

from qsed.masks import DIRECTIONS, combine_gradients, gradient_at, mask


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_mask_matches_offset_formula(direction):
    """The 5x5 mask array, applied by cross-correlation with wrap-around
    boundary (matching the CT cyclic shift used to gather neighbourhoods),
    must reproduce the literal Eq. (4) offset-sum formula pixel for pixel."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(8, 8))

    via_mask = correlate(image.astype(np.int64), mask(direction), mode="wrap")
    via_formula = np.array(
        [[gradient_at(image, y, x, direction) for x in range(8)] for y in range(8)]
    )
    assert np.array_equal(via_mask, via_formula)


def test_g0_and_g90_masks_are_transposes_of_each_other():
    """0 deg and 90 deg are the horizontal/vertical Sobel masks and are
    transposes of one another, as expected for this symmetric family."""
    assert np.array_equal(mask("0"), mask("90").T)


def test_g0_mask_values():
    expected = np.array(
        [
            [0, -1, 0, 1, 0],
            [0, -2, 0, 2, 0],
            [0, -4, 0, 4, 0],
            [0, -2, 0, 2, 0],
            [0, -1, 0, 1, 0],
        ]
    )
    assert np.array_equal(mask("0"), expected)


def test_g90_mask_values():
    expected = np.array(
        [
            [0, 0, 0, 0, 0],
            [-1, -2, -4, -2, -1],
            [0, 0, 0, 0, 0],
            [1, 2, 4, 2, 1],
            [0, 0, 0, 0, 0],
        ]
    )
    assert np.array_equal(mask("90"), expected)


def test_masks_sum_to_zero():
    """Every direction's mask is a high-pass (edge) filter: coefficients
    sum to zero, so a constant-intensity neighbourhood gives zero gradient."""
    for direction in DIRECTIONS:
        assert mask(direction).sum() == 0


def test_combine_gradients_eq5():
    magnitudes = {
        "0": np.array([[1, -5]]),
        "22.5": np.array([[2, 4]]),
        "45": np.array([[-3, 0]]),
        "67.5": np.array([[0, 0]]),
        "90": np.array([[0, 0]]),
        "112.5": np.array([[0, 0]]),
        "135": np.array([[0, 0]]),
        "157.5": np.array([[0, 0]]),
    }
    g = combine_gradients({d: np.abs(v) for d, v in magnitudes.items()})
    assert np.array_equal(g, np.array([[3, 5]]))
