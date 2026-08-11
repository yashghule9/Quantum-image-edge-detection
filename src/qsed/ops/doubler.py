"""Quantum double operation (DO) — paper Sec. 3.1(5), Fig. 9.

|x_n=0>|x_{n-1}>...|x_0>  -->  |2x>, via a cascade of adjacent SWAP gates
that shifts every bit up one position (a left-shift-by-1 / multiply-by-2),
with the fresh top ancilla (initialized |0>) supplying the vacated MSB and
the original LSB position ending at 0.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from qsed.ops._sim import register_to_int, run_and_decode


def build_doubler(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    """n = width of the input register x_{n-1}..x_0; output register (also
    named `x`, reused in place per Fig. 9) is n+1 qubits wide: x[0..n-1] plus
    a fresh top qubit x[n], holding the value 2*x_in."""
    x = QuantumRegister(n + 1, "x")  # x[n] is the fresh top qubit, starts |0>
    qc = QuantumCircuit(x, name="DO")
    for i in reversed(range(1, n + 1)):
        qc.swap(x[i], x[i - 1])
    return qc, {"x": x}


def double(x_val: int, n: int) -> int:
    qc, regs = build_doubler(n)
    result = run_and_decode(qc, {regs["x"]: x_val})  # x_val fits in the low n qubits
    return register_to_int(result, regs["x"])


def classical_double(x_val: int) -> int:
    return 2 * x_val
