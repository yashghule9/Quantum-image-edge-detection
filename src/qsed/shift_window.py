"""Quantum image set shift transformation — paper Sec. 3.2 Step 2, Table 1.

Table 1 walks a single pixel's position register through a 26-step path of
CT(Y+/-1) / CT(X+/-1) cyclic shifts that visits every one of the 24
non-centre cells of the 5x5 neighbourhood exactly once (capturing each with
a Copy into a dedicated register) before returning, via a final 4-move
compound step, to the original position -- reproducing all 25 terms of
Eq. (9).

`TABLE1_STEPS` is that path, transcribed step-for-step from Table 1's 26
rows (each of steps 2-25 is one CT call with a capture; step 26's "two units
leftwards and two units downwards" is expanded into its four constituent
CT calls, none of which capture -- it just closes the loop back to the
original position, which is already known as the input pixel itself).

Two ways to actually gather the neighbourhood are provided:
  - `gather_neighborhood_circuit`: replays the literal Table 1 path using
    the real `ops.cyclic_shift` Qiskit circuits, for small verification
    images (each of the 2^n possible Y/X register values is walked through
    the real CT circuit -- since Y-type and X-type steps never touch the
    same register, the two axes can be walked independently and then
    recombined, which keeps this tractable for demonstration purposes).
  - `gather_neighborhood_vectorized`: the fast `numpy.roll`-based
    equivalent (roll being exactly what a global CT cyclic shift does to
    every pixel simultaneously) used by the real, full-size pipeline.
Both are proven to agree in `tests/test_shift_window.py`.
"""

from __future__ import annotations

import numpy as np

from qsed.ops.cyclic_shift import shift

# (axis, delta, capture) for each of the 28 individual CT calls implied by
# Table 1's 26 steps (steps 2-25: one CT call + capture each; step 26: four
# CT calls, no capture -- see module docstring).
TABLE1_STEPS: list[tuple[str, int, bool]] = [
    ("Y", -1, True),  # step 2  -> I(Y+1, X)
    ("X", -1, True),  # step 3  -> I(Y+1, X+1)
    ("Y", +1, True),  # step 4  -> I(Y, X+1)
    ("Y", +1, True),  # step 5  -> I(Y-1, X+1)
    ("X", +1, True),  # step 6  -> I(Y-1, X)
    ("X", +1, True),  # step 7  -> I(Y-1, X-1)
    ("Y", -1, True),  # step 8  -> I(Y, X-1)
    ("Y", -1, True),  # step 9  -> I(Y+1, X-1)
    ("Y", -1, True),  # step 10 -> I(Y+2, X-1)
    ("X", -1, True),  # step 11 -> I(Y+2, X)
    ("X", -1, True),  # step 12 -> I(Y+2, X+1)
    ("X", -1, True),  # step 13 -> I(Y+2, X+2)
    ("Y", +1, True),  # step 14 -> I(Y+1, X+2)
    ("Y", +1, True),  # step 15 -> I(Y, X+2)
    ("Y", +1, True),  # step 16 -> I(Y-1, X+2)
    ("Y", +1, True),  # step 17 -> I(Y-2, X+2)
    ("X", +1, True),  # step 18 -> I(Y-2, X+1)
    ("X", +1, True),  # step 19 -> I(Y-2, X)
    ("X", +1, True),  # step 20 -> I(Y-2, X-1)
    ("X", +1, True),  # step 21 -> I(Y-2, X-2)
    ("Y", -1, True),  # step 22 -> I(Y-1, X-2)
    ("Y", -1, True),  # step 23 -> I(Y, X-2)
    ("Y", -1, True),  # step 24 -> I(Y+1, X-2)
    ("Y", -1, True),  # step 25 -> I(Y+2, X-2)
    ("X", -1, False),  # step 26, move 1 of 4 (two units leftwards, ...)
    ("X", -1, False),  # step 26, move 2 of 4
    ("Y", +1, False),  # step 26, move 3 of 4 (... two units downwards)
    ("Y", +1, False),  # step 26, move 4 of 4 -> back to I(Y, X)
]


def expected_offsets() -> list[tuple[int, int]]:
    """The (dy, dx) offset captured at each capturing step of Table 1, in
    step order -- i.e. the 24 non-centre terms of Eq. (9)."""
    a = b = 0
    offsets = []
    for axis, delta, capture in TABLE1_STEPS:
        if axis == "Y":
            a -= delta
        else:
            b -= delta
        if capture:
            offsets.append((a, b))
    return offsets


def gather_neighborhood_vectorized(pixels: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """Fast path: neighbor[(dy, dx)][Y, X] = pixels[(Y+dy) mod N, (X+dx) mod N],
    for every (dy, dx) in the 5x5 window including the centre (0, 0)."""
    result: dict[tuple[int, int], np.ndarray] = {}
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            result[(dy, dx)] = np.roll(pixels, shift=(-dy, -dx), axis=(0, 1))
    return result


def _axis_trajectory(start: int, n: int, deltas: list[int]) -> list[int]:
    """Register values after each successive CT(delta) call, via the real
    circuit (`ops.cyclic_shift.shift`), starting from `start`."""
    values = []
    cur = start
    for delta in deltas:
        cur = shift(cur, n, delta)
        values.append(cur)
    return values


def gather_neighborhood_circuit(pixels: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """Slow, literal path: for every pixel, replay Table 1's exact 28-call
    CT sequence through the real Qiskit CT circuits (Y-type and X-type
    calls are independent, so each axis's register trajectory is computed
    once per starting value and the two are recombined). Intended for small
    verification images only -- see `gather_neighborhood_vectorized` for
    the version the real pipeline uses."""
    size = pixels.shape[0]
    n = int(round(np.log2(size)))
    if (1 << n) != size:
        raise ValueError("image side length must be a power of two")

    y_deltas = [delta for axis, delta, _ in TABLE1_STEPS if axis == "Y"]
    x_deltas = [delta for axis, delta, _ in TABLE1_STEPS if axis == "X"]
    y_traj = {y0: _axis_trajectory(y0, n, y_deltas) for y0 in range(size)}
    x_traj = {x0: _axis_trajectory(x0, n, x_deltas) for x0 in range(size)}

    offsets = expected_offsets()
    result = {(dy, dx): np.zeros_like(pixels) for dy, dx in offsets}
    result[(0, 0)] = pixels.copy()

    for y0 in range(size):
        for x0 in range(size):
            cy = cx = 0
            capture_idx = 0
            y_cur, x_cur = y0, x0
            for axis, _delta, capture in TABLE1_STEPS:
                if axis == "Y":
                    y_cur = y_traj[y0][cy]
                    cy += 1
                else:
                    x_cur = x_traj[x0][cx]
                    cx += 1
                if capture:
                    # CT only ever touches the *position* registers, never
                    # the colour register, so a branch that started at
                    # (y0, x0) still carries colour pixels[y0, x0] -- it is
                    # now just tagged with position (y_cur, x_cur). Reading
                    # the result off by its (new) position registers, as
                    # NEQR measurement would, therefore means writing the
                    # *original* colour into the *shifted* coordinate.
                    dy, dx = offsets[capture_idx]
                    result[(dy, dx)][y_cur, x_cur] = pixels[y0, x0]
                    capture_idx += 1
            # Step 26 must close the loop back to the original position.
            assert (y_cur, x_cur) == (y0, x0), "Table 1 path did not return to origin"

    return result
