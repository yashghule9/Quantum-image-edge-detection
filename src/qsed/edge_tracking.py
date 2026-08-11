"""Step 6 — edge tracking, paper Sec. 3.2 Step 6, Eq. (15), Fig. 19.

"When a strong edge point exists in the 24 neighbo[u]rhood of a pixel
centred on the weak edge point, the weak edge point is determined as a
true edge point ..., otherwise the weak edge point is determined as a
false edge point." Strong edge points are always true edges. The final
binary edge map is |B>, B_YX in {0, 1}.
"""

from __future__ import annotations

import numpy as np

from qsed.double_threshold import STRONG, WEAK
from qsed.shift_window import gather_neighborhood_vectorized


def edge_tracking(e: np.ndarray) -> np.ndarray:
    """Eq. (15): B_YX = 1 iff E_YX is a strong edge point, or E_YX is a
    weak edge point with a strong edge point somewhere in its 5x5 (24-cell)
    neighbourhood."""
    strong = e == STRONG
    weak = e == WEAK

    neighborhood = gather_neighborhood_vectorized(strong.astype(np.int64))
    has_strong_neighbor = np.zeros(e.shape, dtype=bool)
    for (dy, dx), arr in neighborhood.items():
        if (dy, dx) == (0, 0):
            continue
        has_strong_neighbor |= arr.astype(bool)

    b = strong | (weak & has_strong_neighbor)
    return b.astype(np.int64)
