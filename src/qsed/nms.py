"""Step 4 — non-maximum suppression, paper Sec. 3.2 Step 4, Eq. (13), Fig. 17.

The paper's rule (quoted in full): "setting the current pixel grayscale
value to 0 if the gradient value is smaller than the two pixels' in its
gradient direction ... If the gradient value of the current pixel is
greater than or equal to the gradient value of the two pixel[s] in its
gradient direction, the current pixel is ... retained."

That specifies the *comparison rule* precisely, but not which two grid
offsets count as "the two pixels in its gradient direction" for each of
the eight labels -- the source figure (Fig. 17) isn't recoverable from the
extracted paper text beyond its general comparator-cascade shape. This
module resolves that with the standard eight-direction chain-code offsets
(the paper's own eight-direction inspiration, ref. [29] Zheng et al., uses
the same convention): the four "primary" directions get their exact unit
offset (0/90 axis-aligned, 45/135 diagonal), and the four "intermediate"
directions (22.5/67.5/112.5/157.5, which aren't exactly representable with
a small integer offset) get the nearest integer grid vector, the well-known
knight's-move-style (1,2)/(2,1) pair -- e.g. arctan(1/2) = 26.57 degrees is
the closest achievable approximation to 22.5 degrees on an integer grid.
This choice is an explicit, documented interpretation, not a verbatim
transcription of Fig. 17.
"""

from __future__ import annotations

import numpy as np

from qsed import masks

# direction -> (dy, dx) unit offset defining its gradient axis; the other
# neighbour used for comparison is simply the opposite offset (-dy, -dx).
DIRECTION_OFFSETS: dict[str, tuple[int, int]] = {
    "0": (0, 1),
    "22.5": (1, 2),
    "45": (1, 1),
    "67.5": (2, 1),
    "90": (1, 0),
    "112.5": (2, -1),
    "135": (1, -1),
    "157.5": (1, -2),
}


def _shifted(g: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """g at offset (dy, dx), cyclic (mod size) boundary -- see
    `shift_window.gather_neighborhood_vectorized` for the identical
    convention used everywhere else in this pipeline."""
    return np.roll(g, shift=(-dy, -dx), axis=(0, 1))


def non_max_suppression(
    g: np.ndarray,
    direction_index: np.ndarray,
    directions: tuple[str, ...] = masks.DIRECTIONS,
    direction_offsets: dict[str, tuple[int, int]] = DIRECTION_OFFSETS,
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (13): returns (G^S, M).

    G^S[Y,X] = G[Y,X] if it is >= both neighbours along its own argmax
    direction (a *maximum* point, kept), else 0 (a *non-maximum* point,
    suppressed). M is the corresponding 0/1 mask (the paper's |M>).

    `directions`/`direction_index` follow `gradient.gradient_magnitude`'s
    convention (direction_index indexes into `directions`); a restricted
    `directions` subset (with a matching `direction_offsets`) is what the
    baselines and small circuit-mode demonstrations use.
    """
    keep = np.ones_like(g, dtype=bool)
    for idx, direction in enumerate(directions):
        dy, dx = direction_offsets[direction]
        neighbor_plus = _shifted(g, dy, dx)
        neighbor_minus = _shifted(g, -dy, -dx)
        this_direction = direction_index == idx
        local_max = (g >= neighbor_plus) & (g >= neighbor_minus)
        keep &= ~this_direction | local_max  # only constrains pixels using this direction

    g_suppressed = np.where(keep, g, 0)
    return g_suppressed, keep.astype(np.int64)
