"""Quantum comparator (QC) — paper Sec. 3.1(1), Fig. 4, cf. Oliveira & Ramos
[30].

Takes two n-qubit registers |A>, |B> and produces two output qubits:
    A > B  ->  C1=1, C0=0
    A < B  ->  C1=0, C0=1
    A == B ->  C1=0, C0=0
|A> and |B> are returned unchanged.

Implementation: a standard MSB-to-LSB "still equal" propagation. At each
bit position i (from the top bit down), while the prefix compared so far is
still equal (tracked by an ancilla eq[i+1]) we test the current bit pair:
  - a_i=1, b_i=0  -> this is the first differing bit and A's prefix is
    bigger, so set C1.
  - a_i=0, b_i=1  -> set C0.
  - a_i==b_i      -> propagate "still equal" down to eq[i].
Once a decision is made, eq drops to 0 and no further bit contributes
(because every later Toffoli/MCX is controlled on eq[i+1] being 1).
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from qsed.ops._sim import register_to_int, run_and_decode


def build_comparator(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    """Build the QC circuit (Fig. 4) for two n-qubit registers."""
    a = QuantumRegister(n, "a")
    b = QuantumRegister(n, "b")
    eq = QuantumRegister(n + 1, "eq")  # eq[n] sentinel, eq[i] = "equal down to bit i"
    c1 = QuantumRegister(1, "c1")
    c0 = QuantumRegister(1, "c0")
    qc = QuantumCircuit(a, b, eq, c1, c0, name="QC")

    qc.x(eq[n])  # eq[n] = 1: "prefix above the top bit" is trivially equal

    for i in reversed(range(n)):
        eq_prev = eq[i + 1]

        # C1 |= eq_prev AND a_i AND (NOT b_i)
        qc.x(b[i])
        qc.mcx([eq_prev, a[i], b[i]], c1[0])
        qc.x(b[i])

        # C0 |= eq_prev AND (NOT a_i) AND b_i
        qc.x(a[i])
        qc.mcx([eq_prev, a[i], b[i]], c0[0])
        qc.x(a[i])

        # eq[i] = eq_prev AND XNOR(a_i, b_i), using b[i] as borrowed scratch
        # space (restored immediately after).
        qc.cx(a[i], b[i])
        qc.x(b[i])
        qc.ccx(eq_prev, b[i], eq[i])
        qc.x(b[i])
        qc.cx(a[i], b[i])

    return qc, {"a": a, "b": b, "eq": eq, "c1": c1, "c0": c0}


def classical_compare(a_val: int, b_val: int) -> tuple[int, int]:
    """Reference (non-circuit) implementation of the QC truth table."""
    if a_val > b_val:
        return 1, 0
    if a_val < b_val:
        return 0, 1
    return 0, 0


def compare(a_val: int, b_val: int, n: int) -> tuple[int, int]:
    """Run the QC circuit on classical inputs a_val, b_val and return (C1, C0)."""
    qc, regs = build_comparator(n)
    result = run_and_decode(qc, {regs["a"]: a_val, regs["b"]: b_val})
    c1 = register_to_int(result, regs["c1"])
    c0 = register_to_int(result, regs["c0"])
    # A, B must be preserved unchanged (Fig. 4).
    assert register_to_int(result, regs["a"]) == a_val
    assert register_to_int(result, regs["b"]) == b_val
    return c1, c0
