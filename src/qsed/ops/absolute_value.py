"""Quantum absolute value operation (AV) — paper Sec. 3.1(4), Fig. 8,
Eq. (6)-(7): |A>, |B> (n-qubit, unsigned) -> |A>, |B>, ||A-B|>.

Sec. 3.1(4)'s text is explicit about the two ingredients: "Quantum
subtractor circuits can ... be designed through a combination of quantum PA
operation and complement operation (CA)" (Eq. 7). The figure itself
(Fig. 8) is not fully legible from the extracted paper text, so this module
implements that textual specification directly, as a concrete, verified-
correct reversible circuit built only from the paper's own PA (`adder.py`)
and CA (`complement.py`) primitives plus Copy-style CNOT fan-out:

  1. d (n+1 qubits) <- 0 : B  (B copied into the low n bits, top bit 0;
     this is B zero-extended to n+1 bits).
  2. d <- NOT(d) bitwise, then d <- d + 1 (mod 2^(n+1))   [d is now the
     (n+1)-bit two's-complement encoding of -B].
  3. d <- d + A  (A zero-extended to n+1 bits)   [d is now the (n+1)-bit
     two's-complement encoding of A-B; d's top qubit is the sign bit,
     because A,B < 2^n means A-B always fits in n+1-bit two's complement].
  4. Apply CA to d (sign = d[n], magnitude = d[0:n]): flips the magnitude
     bits iff the sign bit is 1.
  5. Add (0 or 1) into d[0:n], controlled on the sign qubit (implemented by
     feeding the sign qubit itself as bit 0 of the PA adder's constant
     input, with the rest of that input padded with |0> ancillas) -- i.e. a
     controlled +1, applied only when D was negative.

  Steps 4-5 together are the standard "conditional two's-complement
  negation" that turns a signed two's-complement value into its magnitude:
  if sign=0, both steps are no-ops and d[0:n] is already A-B (>=0); if
  sign=1, step 4 gives the one's complement and step 5's controlled +1
  completes the two's-complement negation, so d[0:n] becomes B-A. Either
  way d[0:n] ends up holding |A-B| exactly (verified in
  `tests/test_ops_circuits.py` by brute force over all A,B for small n).
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from qsed.ops._sim import register_to_int, run_and_decode
from qsed.ops.adder import build_adder
from qsed.ops.complement import build_complement
from qsed.ops.copy import build_copy
from qsed.ops.cyclic_shift import build_ct_plus1


def build_absolute_value(n: int) -> tuple[QuantumCircuit, dict[str, QuantumRegister]]:
    a = QuantumRegister(n, "a")
    b = QuantumRegister(n, "b")
    d = QuantumRegister(n + 1, "d")  # workspace -> final |A-B| in d[0:n]
    a_ext = QuantumRegister(n + 1, "a_ext")
    ct_const = QuantumRegister(n + 1, "ct_const")
    pad = QuantumRegister(max(n - 1, 0), "pad")

    qc = QuantumCircuit(a, b, d, a_ext, ct_const, pad, name="AV")

    # Step 1: d[0:n] <- copy of B (d[n] stays 0), i.e. d = B zero-extended.
    copy_circ, copy_regs = build_copy(n)
    qc.append(copy_circ.to_instruction(), [*b, *d[0:n]])

    # Step 2: d <- NOT(d) ; d <- d + 1 (mod 2^(n+1))  => d = -B (two's complement).
    for i in range(n + 1):
        qc.x(d[i])
    ct_circ, ct_regs = build_ct_plus1(n + 1)
    qc.append(ct_circ.to_instruction(), [*d, *ct_const])

    # Step 3: d <- d + A  (A zero-extended) => d = A - B (two's complement).
    copy_circ2, _ = build_copy(n)
    qc.append(copy_circ2.to_instruction(), [*a, *a_ext[0:n]])
    add_circ, _ = build_adder(n + 1)
    qc.append(add_circ.to_instruction(), [*a_ext, *d])

    # Step 4: CA(d): flip magnitude bits d[0:n] iff sign d[n] = 1.
    ca_circ, _ = build_complement(n)
    qc.append(ca_circ.to_instruction(), [*d])

    # Step 5: controlled +1 into d[0:n], control = sign qubit d[n].
    cadd_circ, _ = build_adder(n)
    qc.append(cadd_circ.to_instruction(), [d[n], *pad, *d[0:n]])

    return qc, {
        "a": a,
        "b": b,
        "d": d,
        "a_ext": a_ext,
        "ct_const": ct_const,
        "pad": pad,
    }


def absolute_value(a_val: int, b_val: int, n: int) -> int:
    qc, regs = build_absolute_value(n)
    result = run_and_decode(qc, {regs["a"]: a_val, regs["b"]: b_val})
    assert register_to_int(result, regs["a"]) == a_val
    assert register_to_int(result, regs["b"]) == b_val
    magnitude_bits = [result[q] for q in regs["d"][0:n]]
    value = 0
    for i, bit in enumerate(magnitude_bits):
        value |= bit << i
    return value


def classical_absolute_value(a_val: int, b_val: int) -> int:
    return abs(a_val - b_val)
