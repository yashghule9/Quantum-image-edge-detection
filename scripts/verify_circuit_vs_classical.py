"""Runnable demonstration tying together this repo's circuit-vs-classical
equivalence evidence in one place (see docs/PAPER_MAPPING.md for the full
picture; the same checks live as proper pytest cases across the test
suite -- this script is just a readable, narrated walkthrough).

Usage:
    python scripts/verify_circuit_vs_classical.py          # fast checks only
    python scripts/verify_circuit_vs_classical.py --slow   # also the ~1 min
                                                             # full toy pipeline check
"""

from __future__ import annotations

import sys

import numpy as np

from qsed.gradient import classical_gradient_component, gradient_via_circuits
from qsed.neqr import encode, state_dict
from qsed.ops import absolute_value as av_mod
from qsed.ops import comparator as qc_mod
from qsed.ops import cyclic_shift as ct_mod
from qsed.ops import doubler as do_mod
from qsed.shift_window import gather_neighborhood_circuit, gather_neighborhood_vectorized


def classical_gradient_component_toy(neighbor_values, terms):
    return sum(coef * neighbor_values[(dy, dx)] for dy, dx, coef in terms)


def check(label: str, condition: bool) -> None:
    status = "OK" if condition else "FAILED"
    print(f"[{status}] {label}")
    if not condition:
        raise SystemExit(1)


def main() -> None:
    slow = "--slow" in sys.argv

    print("== Sec. 2.1 -- NEQR (Fig. 1 / Eq. 2 worked example) ==")
    image = np.array([[0, 100], [200, 255]])
    neqr = encode(image, q=8)
    states = state_dict(neqr)
    check(
        "NEQR basis states match Eq. (2)",
        states == {
            (0, 0): "00000000",
            (0, 1): "01100100",
            (1, 0): "11001000",
            (1, 1): "11111111",
        },
    )

    print("\n== Sec. 3.1 -- basic quantum operations (circuit vs classical) ==")
    check("QC comparator(5, 3) == (1, 0)", qc_mod.compare(5, 3, n=4) == (1, 0))
    check("CT(+1) on a 4-qubit register: 15 -> 0 (wraps)", ct_mod.shift(15, 4, +1) == 0)
    check("DO doubler(6, n=4) == 12", do_mod.double(6, 4) == 12)
    # n=3 here (not 4): AV's internal workspace is 6n+2 qubits, and n=4
    # (26 qubits, a 1 GiB statevector) reliably MemoryErrors on ordinary
    # machines -- see docs/PAPER_MAPPING.md's Limitations section.
    check("AV |5-2| == 3", av_mod.absolute_value(5, 2, n=3) == 3)

    print("\n== Sec. 3.2 Step 2 -- Table 1 neighbourhood gather (circuit vs numpy.roll) ==")
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 16, size=(4, 4))
    circuit_neighborhood = gather_neighborhood_circuit(pixels)
    vector_neighborhood = gather_neighborhood_vectorized(pixels)
    check(
        "all 25 neighbourhood offsets agree",
        all(
            np.array_equal(circuit_neighborhood[off], vector_neighborhood[off])
            for off in vector_neighborhood
        ),
    )

    print("\n== Sec. 3.2 Step 3 -- gradient via DO/PA/AV circuits vs Eq. (4) formula ==")
    terms = [(0, 1, 1), (1, 0, 2), (0, -1, -1), (-1, 0, -2)]
    neighbor_values = {(0, 1): 1, (1, 0): 0, (0, -1): 1, (-1, 0): 1}
    circuit_result = gradient_via_circuits(terms, neighbor_values, q=1, total_width=3)
    classical_result = abs(sum(coef * neighbor_values[(dy, dx)] for dy, dx, coef in terms))
    check(f"circuit={circuit_result} == classical={classical_result}", circuit_result == classical_result)

    if slow:
        print("\n== Full toy six-step pipeline: circuit-mode Step 3 vs reference (~1 min) ==")
        # Same toy 2-direction term set as tests/test_pipeline_smoke.py
        # (kept in sync there; duplicated here rather than imported so this
        # script has no dependency on the test suite's package layout).
        from qsed.double_threshold import double_threshold
        from qsed.edge_tracking import edge_tracking
        from qsed.nms import non_max_suppression
        from qsed.pipeline import detect_edges_with_circuit_gradient

        toy_terms = {
            "toyA": [(0, 1, 1), (1, 0, 2), (0, -1, -1), (-1, 0, -2)],
            "toyB": [(0, -1, 1), (-1, 0, 2), (0, 1, -1), (1, 0, -2)],
        }
        toy_offsets = {"toyA": (0, 1), "toyB": (0, -1)}
        pixels = rng.integers(0, 2, size=(3, 3))
        th = 2.0

        neighborhood = gather_neighborhood_vectorized(pixels)
        directions = tuple(toy_terms)
        magnitudes = {d: np.zeros(pixels.shape, dtype=np.int64) for d in directions}
        for y in range(pixels.shape[0]):
            for x in range(pixels.shape[0]):
                nv = {off: int(arr[y, x]) for off, arr in neighborhood.items()}
                for d in directions:
                    magnitudes[d][y, x] = abs(classical_gradient_component_toy(nv, toy_terms[d]))
        stacked = np.stack([magnitudes[d] for d in directions], axis=0)
        g, direction_index = stacked.max(axis=0), stacked.argmax(axis=0)
        g_s, _m = non_max_suppression(g, direction_index, directions, toy_offsets)
        reference = edge_tracking(double_threshold(g_s, th))

        circuit_pipeline = detect_edges_with_circuit_gradient(
            pixels, th, toy_terms, toy_offsets, q=1, total_width=3
        )
        check("full toy pipeline: circuit-mode == reference", np.array_equal(reference, circuit_pipeline))
    else:
        print("\n(skipping the ~1 minute full toy pipeline check; pass --slow to include it)")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
