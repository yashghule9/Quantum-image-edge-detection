"""Cyclic shift transformation (CT) — paper Sec. 3.1(2), Fig. 5.

CT(+1): |Y> -> |(Y+1) mod 2^n>
CT(-1): |Y> -> |(Y-1) mod 2^n>

Both are just modular addition of the constant 1 (resp. 2^n - 1, which is
-1 mod 2^n) to the register, so they are built directly on top of the PA
adder (`qsed.ops.adder`) rather than a separately re-derived incrementer
circuit: a constant ancilla register is prepared with X gates to the
appropriate binary constant, PA adds it into Y in place, and the same X
gates are re-applied to uncompute the (still-classical, unentangled)
constant register back to |0> so it leaves no garbage behind.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from qsed.ops._sim import register_to_int, run_and_decode
from qsed.ops.adder import build_adder


def _build_ct(n: int, constant: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    y = QuantumRegister(n, "y")
    const = QuantumRegister(n, "const")
    qc = QuantumCircuit(y, const, name=f"CT(+{constant})")

    for i in range(n):
        if (constant >> i) & 1:
            qc.x(const[i])

    adder_core, adder_regs = build_adder(n)
    qc.append(
        adder_core.to_instruction(),
        [*const, *y],  # a=const (unchanged), b=y (becomes y+const)
    )

    for i in range(n):
        if (constant >> i) & 1:
            qc.x(const[i])  # uncompute the (still-basis-state) constant register

    return qc, {"y": y, "const": const}


def build_ct_plus1(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    """CT(+1): |Y> -> |(Y+1) mod 2^n>."""
    return _build_ct(n, 1)


def build_ct_minus1(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    """CT(-1): |Y> -> |(Y-1) mod 2^n>  (adds the constant 2^n - 1)."""
    return _build_ct(n, (1 << n) - 1)


def shift(y_val: int, n: int, delta: int) -> int:
    """Run CT(+1) or CT(-1) (delta in {+1, -1}) on a classical input."""
    if delta == 1:
        qc, regs = build_ct_plus1(n)
    elif delta == -1:
        qc, regs = build_ct_minus1(n)
    else:
        raise ValueError("delta must be +1 or -1 (paper only defines CT(+1)/CT(-1))")
    result = run_and_decode(qc, {regs["y"]: y_val})
    assert register_to_int(result, regs["const"]) == 0  # cleanly uncomputed
    return register_to_int(result, regs["y"])


def classical_shift(y_val: int, n: int, delta: int) -> int:
    """Reference: (y_val + delta) mod 2^n."""
    return (y_val + delta) % (1 << n)
