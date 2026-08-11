"""Quantum copy operation — paper Sec. 3.1(6), Fig. 10.

|x>|0>^n -> |x>|x>, via CNOT fan-out from each qubit of x into a matching
fresh ancilla register.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from qsed.ops._sim import register_to_int, run_and_decode


def build_copy(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    x = QuantumRegister(n, "x")
    out = QuantumRegister(n, "out")
    qc = QuantumCircuit(x, out, name="Copy")
    for i in range(n):
        qc.cx(x[i], out[i])
    return qc, {"x": x, "out": out}


def copy(x_val: int, n: int) -> int:
    qc, regs = build_copy(n)
    result = run_and_decode(qc, {regs["x"]: x_val})
    assert register_to_int(result, regs["x"]) == x_val
    return register_to_int(result, regs["out"])
