"""Tests for qsed.pipeline — Fig. 11 workflow orchestration."""

import numpy as np
import pytest

from qsed.double_threshold import double_threshold
from qsed.edge_tracking import edge_tracking
from qsed.nms import non_max_suppression
from qsed.pipeline import detect_edges, detect_edges_with_circuit_gradient
from qsed.shift_window import gather_neighborhood_vectorized

# A small toy 2-direction term set (see qsed.gradient / qsed.pipeline module
# docstrings for why real Sobel masks aren't tractable in circuit mode).
TOY_TERMS = {
    "toyA": [(0, 1, 1), (1, 0, 2), (0, -1, -1), (-1, 0, -2)],
    "toyB": [(0, -1, 1), (-1, 0, 2), (0, 1, -1), (1, 0, -2)],
}
TOY_OFFSETS = {"toyA": (0, 1), "toyB": (0, -1)}


def _classical_component(neighbor_values, terms):
    return sum(coef * neighbor_values[(dy, dx)] for dy, dx, coef in terms)


def _reference_toy_pipeline(pixels: np.ndarray, th: float) -> np.ndarray:
    """Same six-step workflow as detect_edges_with_circuit_gradient, but
    with Step 3 computed by the plain Eq. (4)-style formula instead of
    real circuits -- the "vectorized-equivalent" reference for the toy
    direction set."""
    neighborhood = gather_neighborhood_vectorized(pixels)
    size = pixels.shape[0]
    directions = tuple(TOY_TERMS)
    magnitudes = {d: np.zeros((size, size), dtype=np.int64) for d in directions}
    for y in range(size):
        for x in range(size):
            neighbor_values = {off: int(arr[y, x]) for off, arr in neighborhood.items()}
            for d in directions:
                magnitudes[d][y, x] = abs(_classical_component(neighbor_values, TOY_TERMS[d]))

    stacked = np.stack([magnitudes[d] for d in directions], axis=0)
    g = np.max(stacked, axis=0)
    direction_index = np.argmax(stacked, axis=0)
    g_suppressed, _m = non_max_suppression(g, direction_index, directions, TOY_OFFSETS)
    e = double_threshold(g_suppressed, th)
    return edge_tracking(e)


def test_detect_edges_smoke_bright_square():
    """A bright square on a dark background should be detected as a closed
    ring of edges roughly following its boundary, and the flat interior /
    exterior should not fire."""
    pixels = np.zeros((16, 16), dtype=np.int64)
    pixels[6:10, 6:10] = 255

    b = detect_edges(pixels, th=200.0)

    assert b.dtype == np.int64
    assert b.shape == pixels.shape
    assert b.sum() > 0  # something was detected
    assert b[0, 0] == 0  # flat background: no edge
    assert b[7, 7] == 0  # flat interior: no edge
    # at least one boundary pixel of the square fires
    boundary = [(5, 7), (10, 7), (7, 5), (7, 10)]
    assert any(b[y, x] == 1 for y, x in boundary)


def test_detect_edges_flat_image_has_no_edges():
    pixels = np.full((8, 8), 42, dtype=np.int64)
    b = detect_edges(pixels, th=1.0)
    assert np.all(b == 0)


@pytest.mark.slow
def test_circuit_pipeline_matches_reference_on_tiny_image():
    """Full six-step pipeline with Step 3 computed by real DO/PA/AV
    circuits (`detect_edges_with_circuit_gradient`) agrees exactly with
    the plain-formula reference on a tiny image. Several dozen AV-circuit
    calls -> a minute or two; skipped by default, run with `-m slow`."""
    rng = np.random.default_rng(9)
    pixels = rng.integers(0, 2, size=(3, 3))
    th = 2.0

    reference = _reference_toy_pipeline(pixels, th)
    circuit_result = detect_edges_with_circuit_gradient(
        pixels, th, TOY_TERMS, TOY_OFFSETS, q=1, total_width=3
    )
    assert np.array_equal(reference, circuit_result)
