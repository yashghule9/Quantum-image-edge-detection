"""Complement operation (CA) — paper Sec. 3.1(4), Fig. 7, Eq. (6).

For a signed binary integer x = x_n x_{n-1} ... x_1 x_0 with sign bit x_n
(0 = positive, 1 = negative):

    [x]_CA = 0, x_{n-1} x_{n-2} ... x_0            if x_n = 0
           = 1, x̄_{n-1} x̄_{n-2} ... x̄_0            if x_n = 1

i.e. the magnitude bits are bitwise-flipped exactly when the sign bit is
set, and the sign bit itself is left untouched. This is realized in place
by a single CNOT fan-out from the sign qubit into every magnitude qubit
(CNOT(x_n, x_i) flips x_i iff x_n=1) -- self-inverse, so applying CA twice
is the identity, matching Eq. (6).
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from qsed.ops._sim import register_to_int, run_and_decode


def build_complement(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    """n = number of magnitude bits; register `x` is n+1 qubits wide, with
    x[n] the sign bit (matches Eq. (6)'s x_n) and x[0..n-1] the magnitude."""
    x = QuantumRegister(n + 1, "x")
    qc = QuantumCircuit(x, name="CA")
    sign = x[n]
    for i in range(n):
        qc.cx(sign, x[i])
    return qc, {"x": x}


def complement(x_val: int, n: int) -> int:
    """x_val encodes sign bit at position n, magnitude in bits [0, n)."""
    qc, regs = build_complement(n)
    result = run_and_decode(qc, {regs["x"]: x_val})
    return register_to_int(result, regs["x"])


def classical_complement(x_val: int, n: int) -> int:
    sign = (x_val >> n) & 1
    magnitude = x_val & ((1 << n) - 1)
    if sign:
        magnitude = magnitude ^ ((1 << n) - 1)
    return (sign << n) | magnitude
