# Paper → code map

Paper: Wenjie Liu & Lu Wang, "Quantum image edge detection based on
eight-direction Sobel operator for NEQR," arXiv:2310.03037 (2023).

## Section 2 — Background

| Paper | Code |
|---|---|
| Sec. 2.1, Eq. (1)-(2), Fig. 1 (NEQR representation) | [`src/qsed/neqr.py`](../src/qsed/neqr.py) — `encode`/`decode`; `tests/test_neqr.py` reproduces Fig. 1/Eq. (2)'s 2x2 example exactly |
| Sec. 2.2, Fig. 2 (5x5 neighbourhood window) | [`src/qsed/shift_window.py`](../src/qsed/shift_window.py) |
| Sec. 2.2, Fig. 3, Eq. (3) (eight 5x5 masks) | [`src/qsed/masks.py`](../src/qsed/masks.py) — derived from Eq. (4)'s terms, not hand-copied from Eq. (3) (see Interpretation notes below) |
| Sec. 2.2, Eq. (4) (per-direction gradient formulas) | [`src/qsed/masks.py`](../src/qsed/masks.py) `terms()`/`gradient_at()`; [`src/qsed/gradient.py`](../src/qsed/gradient.py) `gradient_component()` |
| Sec. 2.2, Eq. (5) (G = max\|G^d\|) | [`src/qsed/masks.py`](../src/qsed/masks.py) `combine_gradients()`; [`src/qsed/gradient.py`](../src/qsed/gradient.py) `gradient_magnitude()` |

## Section 3.1 — Basic quantum operations

| Paper | Code |
|---|---|
| (1) QC, Fig. 4 | [`src/qsed/ops/comparator.py`](../src/qsed/ops/comparator.py) |
| (2) CT, Fig. 5 | [`src/qsed/ops/cyclic_shift.py`](../src/qsed/ops/cyclic_shift.py) |
| (3) PA, Fig. 6 | [`src/qsed/ops/adder.py`](../src/qsed/ops/adder.py) |
| (4) AV, Fig. 8, Eq. (6)-(7) | [`src/qsed/ops/absolute_value.py`](../src/qsed/ops/absolute_value.py) |
| CA, Fig. 7, Eq. (6) | [`src/qsed/ops/complement.py`](../src/qsed/ops/complement.py) |
| (5) DO, Fig. 9 | [`src/qsed/ops/doubler.py`](../src/qsed/ops/doubler.py) |
| (6) Copy, Fig. 10 | [`src/qsed/ops/copy.py`](../src/qsed/ops/copy.py) |

Every one of these is a real `qiskit.QuantumCircuit`, simulated with
`qiskit.quantum_info.Statevector` and checked against plain integer
arithmetic exhaustively (or, where the qubit count makes exhaustive
checking too slow, by random sampling) in `tests/test_ops_circuits.py`.

## Section 3.2 — Six-step workflow (Fig. 11)

| Paper | Code |
|---|---|
| Step 1, NEQR preparation | [`src/qsed/neqr.py`](../src/qsed/neqr.py) |
| Step 2, Table 1 (26-step shift/gather) | [`src/qsed/shift_window.py`](../src/qsed/shift_window.py) — `TABLE1_STEPS` is the literal 26-row table; `gather_neighborhood_circuit` replays it with the real CT circuits, `gather_neighborhood_vectorized` is the fast `numpy.roll` equivalent used everywhere else; `tests/test_shift_window.py` proves they agree |
| Step 3, Eq. (9)-(12), Figs. 12-16 | [`src/qsed/gradient.py`](../src/qsed/gradient.py) |
| Step 4, Eq. (13), Fig. 17 | [`src/qsed/nms.py`](../src/qsed/nms.py) |
| Step 5, Eq. (14), Fig. 18 | [`src/qsed/double_threshold.py`](../src/qsed/double_threshold.py) |
| Step 6, Eq. (15), Fig. 19 | [`src/qsed/edge_tracking.py`](../src/qsed/edge_tracking.py) |
| Fig. 11 (orchestration) | [`src/qsed/pipeline.py`](../src/qsed/pipeline.py) `detect_edges` |

## Section 4 — Complexity and experiments

| Paper | Code |
|---|---|
| Sec. 4.1, Table 2 | [`src/qsed/complexity.py`](../src/qsed/complexity.py) |
| Sec. 4.2, Eq. (16) (MSE) | [`src/qsed/metrics.py`](../src/qsed/metrics.py) |
| Sec. 4.2, Fig. 20 / Table 3 | [`experiments/run_benchmark.py`](../experiments/run_benchmark.py) |
| Two-direction baseline (Fan et al. [23]) | [`src/qsed/baselines/two_direction.py`](../src/qsed/baselines/two_direction.py) |
| Four-direction baseline (Chetia et al. [27, 28]) | [`src/qsed/baselines/four_direction.py`](../src/qsed/baselines/four_direction.py) |

## Interpretation notes (where the source text was ambiguous)

The extracted paper text gives some figures only as captions/OCR'd
diagrams without full gate-level detail, and a few things aren't specified
in prose either. Where that happened, a concrete, documented, tested
decision was made rather than guessing silently:

- **Eq. (3)'s printed matrices vs. Eq. (4)'s formulas.** Cross-checking
  the two shows Eq. (3)'s matrices are typeset with rows indexed by
  X-offset and columns by Y-offset — transposed relative to Fig. 2's
  p(i, j) / this codebase's `pixels[Y, X]` convention. `masks.py` derives
  every mask from Eq. (4)'s explicit offset terms (the unambiguous source)
  rather than re-transcribing Eq. (3), sidestepping that transpose as a
  possible bug. `tests/test_masks.py` cross-checks both directly.

- **Fig. 8 (AV).** The text names its ingredients precisely ("PA operation
  and complement operation (CA)", Eq. 7) but the wiring diagram isn't
  fully recoverable. `ops/absolute_value.py` implements a concrete,
  verified-correct circuit built only from PA/CA/Copy that satisfies that
  specification (two's-complement subtraction via CA+PA, then a
  CA-plus-controlled-increment step to convert the signed difference to
  its magnitude) — see that module's docstring for the step-by-step
  derivation and `tests/test_ops_circuits.py` for exhaustive/sampled
  verification.

- **Fig. 17 (non-maximum suppression neighbour offsets).** Eq. (13) gives
  the comparison *rule* ("greater than or equal to the two pixels in its
  gradient direction") but not which two grid offsets that means for each
  of the eight direction labels. `nms.py` uses the standard eight-direction
  chain-code offsets (unit offsets for the four primary directions,
  knight's-move-style (1,2)/(2,1) offsets — the closest integer
  approximation to 22.5 degrees etc. — for the four intermediate ones),
  the same convention used in ref. [29] (Zheng et al.), which this paper
  cites as its source for the eight-direction idea.

- **Table 3's MSE reference image.** Eq. (16) defines MSE between any two
  same-size images, but the paper's Table 3 doesn't specify, in the text
  available here, what the reference image R actually is for its "fewer
  false edges -> smaller MSE" claim. `experiments/run_benchmark.py` uses
  scikit-image's Canny detector output (edge maps scaled to {0, 255}) as a
  documented, reproducible reference proxy — this makes the three
  algorithms' *relative* MSE ordering meaningful, but exact reproduction
  of the paper's own MSE numbers/ordering is not expected or claimed.

## Limitations (also noted inline where relevant)

- **No full-scale circuit simulation.** A real Sobel direction's full
  Eq. (4) term list forces the AV combination step in `gradient.py` past
  what this machine can hold as a Statevector: even at the smallest
  possible pixel width (q=1), `total_width=4` is required, whose AV step
  alone needs 6*4+2 = 26 qubits — a 2^26-entry complex128 array (1 GiB),
  which fails with a `MemoryError` here, not just runs slowly (confirmed
  empirically; see the history of `tests/test_gradient_equiv.py`). This is
  a concrete instance of the exact qubit-count wall the paper's own Sec. 5
  conclusion names as the reason quantum image processing can't yet run at
  real scale on hardware. Circuit-mode demonstrations in this repo
  therefore use either very small qubit widths at the level of individual
  Sec. 3.1 operations (fully exhaustive/sampled), or small hand-picked toy
  term sets for the composed gradient/pipeline demonstrations
  (`tests/test_gradient_equiv.py`, `tests/test_pipeline_smoke.py`) — never
  the production eight-direction masks at realistic pixel widths.
- **Real images use the vectorized path exclusively**, matching how the
  paper's own Sec. 4.2 experiments were run (classical MATLAB simulation
  of unit vectors/unitary matrices, not literal hardware execution).
- **Noise-free**, as in the paper (Sec. 5 names anti-noise QSED as future
  work, not something this paper — or this implementation — addresses).
- **Measurement is abstracted away**: `NEQRImage`/pipeline functions work
  with definite classical arrays throughout, matching the paper's own
  simplification that NEQR states are always classical basis states (see
  `ops/_sim.py`'s docstring) rather than modelling projective measurement
  statistics.
- **Test images are substitutes** for Lena/Livingroom/House/Pirate (see
  `experiments/run_benchmark.py`'s docstring) for licensing/ethical
  reasons; Cameraman is used as-is (scikit-image's `camera()` sample is
  the same well-known image).
