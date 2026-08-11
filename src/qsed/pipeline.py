"""Six-step edge-detection workflow orchestration — paper Sec. 3.2, Fig. 11.

`detect_edges` wires together Steps 1-6 (NEQR prepare -> shift/gather ->
gradient -> non-max suppression -> double threshold -> edge tracking) using
the fast, vectorized implementation of each step -- this is what the
baselines (`qsed.baselines`) and the benchmark (`experiments/`) use, and
it's what makes running on real 512x512 images tractable at all.

`detect_edges_with_circuit_gradient` is the literal circuit-mode
counterpart promised for small verification images: it computes Step 3
(the gradient) with the real DO/PA/AV Qiskit circuits
(`gradient.gradient_via_circuits`) instead of the vectorized formula, and
reuses the same vectorized Steps 4-6 for suppression/thresholding/tracking
(those are boolean comparisons; the real QC comparator circuit's
correctness for exactly this kind of comparison is already established
exhaustively in `tests/test_ops_circuits.py`, so re-deriving it per pixel
here would not add evidence, only runtime). As established in
`gradient.py` and `tests/test_gradient_equiv.py`, a real Sobel direction's
full term list forces the AV combination step past what this machine can
hold as a Statevector (26+ qubits), so this circuit-mode path is exercised
with a small, explicitly toy direction set rather than the production
eight-direction Sobel masks -- seeing both paths agree on that toy scenario
is the evidence that the vectorized pipeline is a faithful stand-in for a
literal circuit realization at full (real-image) scale.
"""

from __future__ import annotations

import numpy as np

from qsed import double_threshold as dt
from qsed import edge_tracking as et
from qsed import gradient
from qsed import masks
from qsed import nms


def detect_edges(
    pixels: np.ndarray, th: float, directions: tuple[str, ...] = masks.DIRECTIONS
) -> np.ndarray:
    """The full Fig. 11 workflow (vectorized): Steps 3-6 applied to a plain
    grayscale pixel array, returning the final binary edge map |B> (Eq. 15).
    `directions` lets baselines reuse this with a restricted direction set."""
    g, direction_index = gradient.gradient_magnitude(pixels, directions)
    g_suppressed, _m = nms.non_max_suppression(g, direction_index, directions)
    e = dt.double_threshold(g_suppressed, th)
    return et.edge_tracking(e)


def detect_edges_with_circuit_gradient(
    pixels: np.ndarray,
    th: float,
    term_sets: dict[str, list[tuple[int, int, int]]],
    direction_offsets: dict[str, tuple[int, int]],
    q: int,
    total_width: int,
) -> np.ndarray:
    """Circuit-mode Step 3 (real DO/PA/AV circuits, one `gradient_via_circuits`
    call per pixel per toy direction in `term_sets`) followed by the same
    vectorized Steps 4-6 `detect_edges` uses. Only tractable for small
    images and small `term_sets` (see module docstring)."""
    from qsed.shift_window import gather_neighborhood_vectorized

    directions = tuple(term_sets)
    neighborhood = gather_neighborhood_vectorized(pixels)
    size = pixels.shape[0]

    magnitudes = {d: np.zeros((size, size), dtype=np.int64) for d in directions}
    for y in range(size):
        for x in range(size):
            neighbor_values = {offset: int(arr[y, x]) for offset, arr in neighborhood.items()}
            for d in directions:
                magnitudes[d][y, x] = gradient.gradient_via_circuits(
                    term_sets[d], neighbor_values, q, total_width
                )

    stacked = np.stack([magnitudes[d] for d in directions], axis=0)
    g = np.max(stacked, axis=0)
    direction_index = np.argmax(stacked, axis=0)

    g_suppressed, _m = nms.non_max_suppression(
        g, direction_index, directions, direction_offsets
    )
    e = dt.double_threshold(g_suppressed, th)
    return et.edge_tracking(e)
