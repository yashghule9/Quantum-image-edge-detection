"""Four-direction QSED baseline — Chetia et al. [27, 28], used for the
Table 3 / Fig. 20 comparison. Adds the two diagonals (45 deg, 135 deg) to
the two-direction baseline, again reusing Steps 3-6 with a restricted
direction set."""

from __future__ import annotations

import numpy as np

from qsed import pipeline

DIRECTIONS: tuple[str, ...] = ("0", "45", "90", "135")


def detect_edges(pixels: np.ndarray, th: float) -> np.ndarray:
    return pipeline.detect_edges(pixels, th, directions=DIRECTIONS)
