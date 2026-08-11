"""Tests for qsed.baselines — the Table 3 / Fig. 20 comparison algorithms."""

import numpy as np

from qsed import pipeline
from qsed.baselines import four_direction, two_direction


def _diagonal_step_image(size: int) -> np.ndarray:
    """A clean 45-degree diagonal edge: bright above the anti-diagonal,
    dark below it -- the kind of edge the paper claims two-direction Sobel
    under-detects relative to eight-direction."""
    y, x = np.mgrid[0:size, 0:size]
    return np.where(y + x < size, 255, 0).astype(np.int64)


def test_baseline_direction_sets():
    assert two_direction.DIRECTIONS == ("0", "90")
    assert four_direction.DIRECTIONS == ("0", "45", "90", "135")


def test_baselines_produce_binary_maps_of_correct_shape():
    pixels = _diagonal_step_image(16)
    for detect in (two_direction.detect_edges, four_direction.detect_edges):
        b = detect(pixels, th=200.0)
        assert b.shape == pixels.shape
        assert set(np.unique(b)).issubset({0, 1})


def test_eight_direction_detects_at_least_as_much_diagonal_edge_as_two_direction():
    """Qualitative check matching the paper's Fig. 20 / Sec. 4.2 claim that
    the eight-direction operator captures more (in particular diagonal)
    edge detail than the two-direction baseline."""
    pixels = _diagonal_step_image(32)
    th = 200.0

    two_dir = two_direction.detect_edges(pixels, th)
    four_dir = four_direction.detect_edges(pixels, th)
    eight_dir = pipeline.detect_edges(pixels, th)

    assert eight_dir.sum() >= two_dir.sum()
    assert eight_dir.sum() >= four_dir.sum()
