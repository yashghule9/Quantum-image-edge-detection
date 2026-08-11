"""Reversible parallel adder (PA) — paper Sec. 3.1(3), Fig. 6.

|A>, |B>  ->  |A>, |A+B>  (in place on the B register; the paper's Fig. 6
draws |A+B> as a third, separately-labelled wire, but since |A>'s wire is
untouched and |B>'s wire is what carries the sum out, this is the standard
"in-place adder, output relabelled" convention used throughout the paper's
figures -- e.g. Fig. 5's CT circuit relabels |Y> to |(Y+/-1) mod 2^n> on the
very same wire.)

We build this from Qiskit's `ModularAdderGate` (`qiskit.circuit.library`,
the current form of the Cuccaro/CDKM-style ripple-carry adder family)
rather than re-deriving a ripple-carry adder from scratch: it is a
peer-reviewed, well-tested reversible adder circuit realizing exactly the
modular in-place addition PA needs (no ancilla qubits required), so reusing
it avoids reinventing -- and risking bugs in -- carry-chain arithmetic that
isn't the novel part of this paper.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import ModularAdderGate

from qsed.ops._sim import register_to_int, run_and_decode


def build_adder(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    """Build the PA circuit (Fig. 6): |A>,|B> -> |A>,|(A+B) mod 2^n>."""
    a = QuantumRegister(n, "a")
    b = QuantumRegister(n, "b")
    qc = QuantumCircuit(a, b, name="PA")
    qc.append(ModularAdderGate(n), [*a, *b])
    return qc, {"a": a, "b": b}


def classical_add(a_val: int, b_val: int, n: int) -> int:
    """Reference: (a_val + b_val) mod 2^n."""
    return (a_val + b_val) % (1 << n)


def add(a_val: int, b_val: int, n: int) -> int:
    """Run the PA circuit on classical inputs and return (a_val+b_val) mod 2^n."""
    qc, regs = build_adder(n)
    result = run_and_decode(qc, {regs["a"]: a_val, regs["b"]: b_val})
    assert register_to_int(result, regs["a"]) == a_val
    return register_to_int(result, regs["b"])
