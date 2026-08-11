"""Two-direction QSED baseline — Fan et al. [23], used for the Table 3 /
Fig. 20 comparison. Horizontal (0 deg) and vertical (90 deg) Sobel only,
reusing the same Steps 3-6 machinery as the full eight-direction pipeline
with a restricted direction set."""

from __future__ import annotations

import numpy as np

from qsed import pipeline

DIRECTIONS: tuple[str, ...] = ("0", "90")


def detect_edges(pixels: np.ndarray, th: float) -> np.ndarray:
    return pipeline.detect_edges(pixels, th, directions=DIRECTIONS)
