# qsed — Eight-Direction Sobel Quantum Image Edge Detection (NEQR)

A section-by-section reference implementation of:

> Wenjie Liu & Lu Wang, "Quantum image edge detection based on eight-direction
> Sobel operator for NEQR," arXiv:2310.03037 (2023).

See **[docs/PAPER_MAPPING.md](docs/PAPER_MAPPING.md)** for the full
equation/figure → code map and an explicit list of where this
implementation had to make a documented interpretive choice (the source
PDF's figures aren't all fully recoverable as text) or a documented
departure from the paper (mainly: classical-simulator qubit limits, and
test-image substitutions).

## What's here

- **NEQR representation** (Sec. 2.1) — [`src/qsed/neqr.py`](src/qsed/neqr.py)
- **The six basic quantum operations** (Sec. 3.1: QC, CT, PA, CA, AV, DO,
  Copy) — [`src/qsed/ops/`](src/qsed/ops/), each a real Qiskit circuit,
  exhaustively verified against plain integer arithmetic
- **Eight-direction Sobel masks** (Sec. 2.2) — [`src/qsed/masks.py`](src/qsed/masks.py)
- **The six-step edge-detection workflow** (Sec. 3.2 / Fig. 11):
  neighbourhood shift (Table 1), gradient calculation, non-maximum
  suppression, double threshold detection, edge tracking — one module each
  under [`src/qsed/`](src/qsed/), wired together in
  [`src/qsed/pipeline.py`](src/qsed/pipeline.py)
- **Circuit-complexity model** (Sec. 4.1, Table 2) — [`src/qsed/complexity.py`](src/qsed/complexity.py)
- **Two- and four-direction baselines** for comparison (Fan et al. / Chetia
  et al.) — [`src/qsed/baselines/`](src/qsed/baselines/)
- **Benchmark** reproducing the qualitative Fig. 20 grid and a Table-3-style
  MSE report — [`experiments/run_benchmark.py`](experiments/run_benchmark.py)

A real, full quantum-state simulation of the composed circuits over a
512×512 image is computationally impossible on any classical machine (it
would need a state vector over hundreds of qubits). This implementation is
therefore a **hybrid**: every atomic and composite building block (Sec. 3.1
ops, the Table 1 neighbourhood gather, the gradient's DO→PA→AV composition)
is realized as a real Qiskit circuit and verified against classical
arithmetic; the full pipeline used for actual images is a bit-exact
NumPy re-implementation of the same six-step workflow — the same trick the
paper's own authors used (MATLAB unit vectors/unitary matrices standing in
for quantum state simulation, Sec. 4.2). Details and the concrete qubit
counts that make full-scale circuit simulation infeasible are in
[docs/PAPER_MAPPING.md](docs/PAPER_MAPPING.md).

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the tests

```bash
pytest -q                 # fast suite (~2-6 min; every op/step verified against classical arithmetic)
pytest -q -m slow         # additional multi-minute Statevector demonstrations (skipped by default)
```

## Narrated circuit-vs-classical walkthrough

```bash
python scripts/verify_circuit_vs_classical.py          # fast checks
python scripts/verify_circuit_vs_classical.py --slow    # + ~1 min full toy pipeline check
```

A readable, standalone script that runs the same circuit-vs-classical
equivalence checks used across the test suite (NEQR, each Sec. 3.1 op,
Table 1's neighbourhood gather and the gradient's DO/PA/AV composition, and
optionally the full six-step toy pipeline) with narrated pass/fail output.

## Running the benchmark

```bash
python experiments/run_benchmark.py
```

Produces, in `experiments/results/`:
- `<image>_comparison.png` — original / two-direction / four-direction /
  eight-direction edge maps side by side (a Fig. 20 analog)
- `mse_report.md` / `mse_report.csv` — a Table 3-style MSE comparison

## Project layout

```
src/qsed/
  neqr.py                    Sec 2.1  — NEQR encode/decode
  ops/                        Sec 3.1  — QC, CT, PA, CA, AV, DO, Copy circuits
  masks.py                   Sec 2.2  — eight 5x5 Sobel masks, Eq. (3)-(5)
  shift_window.py            Sec 3.2 Step 2 / Table 1 — neighbourhood gather
  gradient.py                Sec 3.2 Step 3 — Eq. (9)-(12)
  nms.py                     Sec 3.2 Step 4 — Eq. (13)
  double_threshold.py        Sec 3.2 Step 5 — Eq. (14)
  edge_tracking.py           Sec 3.2 Step 6 — Eq. (15)
  pipeline.py                 Fig. 11  — workflow orchestration
  complexity.py               Sec 4.1  — Table 2
  baselines/                  two-/four-direction comparison algorithms
  metrics.py                  Sec 4.2  — Eq. (16), MSE
tests/                        one file per module above
experiments/run_benchmark.py  Sec 4.2  — Fig. 20 / Table 3 reproduction
scripts/verify_circuit_vs_classical.py   narrated circuit-vs-classical demo
docs/PAPER_MAPPING.md         full equation/figure -> code map + limitations
```
