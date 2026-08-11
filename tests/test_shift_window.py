"""Tests for qsed.shift_window — Sec. 3.2 Step 2 / Table 1."""

import numpy as np
import pytest

from qsed.shift_window import (
    TABLE1_STEPS,
    expected_offsets,
    gather_neighborhood_circuit,
    gather_neighborhood_vectorized,
)


def test_expected_offsets_cover_the_5x5_neighborhood_minus_centre():
    offsets = expected_offsets()
    assert len(offsets) == 24
    assert len(set(offsets)) == 24  # every non-centre cell visited exactly once
    full_5x5 = {(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)}
    assert set(offsets) | {(0, 0)} == full_5x5


def test_table1_has_28_ct_calls_24_capturing():
    assert len(TABLE1_STEPS) == 28
    assert sum(1 for *_ , capture in TABLE1_STEPS if capture) == 24


def test_vectorized_matches_direct_indexing():
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, size=(8, 8))
    neighborhood = gather_neighborhood_vectorized(pixels)
    size = pixels.shape[0]
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            expected = np.array(
                [
                    [pixels[(y + dy) % size, (x + dx) % size] for x in range(size)]
                    for y in range(size)
                ]
            )
            assert np.array_equal(neighborhood[(dy, dx)], expected)


def test_circuit_replay_matches_vectorized_on_small_image():
    """Replays the literal Table 1 CT-circuit path (Qiskit-simulated) for
    every pixel of a small image and checks it agrees exactly with the fast
    numpy.roll path used for real images."""
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 16, size=(8, 8))  # n=3, big enough to avoid +-2 aliasing

    circuit_result = gather_neighborhood_circuit(pixels)
    vector_result = gather_neighborhood_vectorized(pixels)

    assert set(circuit_result) == set(vector_result)
    for offset in vector_result:
        assert np.array_equal(circuit_result[offset], vector_result[offset]), offset
