"""Shared helpers for building/testing the Sec. 3.1 quantum-operation
circuits on classical (computational basis state) inputs.

Every operation in this paper is applied to NEQR images, which only ever put
individual pixels in *computational basis states* (the superposition in
Eq. (1) is over pixel *position*, not over a given pixel's grayscale value).
So every module in Sec. 3.1 only ever needs to be correct on classical
basis-state inputs -- there is no genuine amplitude interference to reason
about. That is what makes it meaningful to cross-check these circuits
against plain integer arithmetic, and also what justifies Sec 4's use of a
bit-exact classical re-implementation for whole images.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit
from qiskit.quantum_info import Statevector


def set_register(circuit: QuantumCircuit, register, value: int) -> None:
    """Prepend X gates so `register` (qubit 0 = LSB) starts in |value>."""
    width = len(register)
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} does not fit in {width} qubits")
    for i in range(width):
        if (value >> i) & 1:
            circuit.x(register[i])


def register_to_int(bit_of: dict[Qubit, int], register) -> int:
    """Decode an integer from a {qubit: bit} map (qubit 0 = LSB)."""
    value = 0
    for i, qubit in enumerate(register):
        value |= bit_of[qubit] << i
    return value


def run_and_decode(circuit: QuantumCircuit, inputs: dict) -> dict[Qubit, int]:
    """Run `circuit` starting from the classical basis state given by
    `inputs` ({register: int_value}) and return {qubit: bit} for the
    (unique, since the whole computation is classical-reversible on a
    classical input) resulting basis state.
    """
    prep = QuantumCircuit(*circuit.qregs)
    for register, value in inputs.items():
        set_register(prep, register, value)
    full = prep.compose(circuit)

    sv = Statevector.from_instruction(full)
    probs = sv.probabilities_dict()
    outcome, prob = max(probs.items(), key=lambda kv: kv[1])
    if prob < 1 - 1e-6:
        raise AssertionError(
            f"expected a deterministic basis-state output, got a superposition: {probs}"
        )
    # Qiskit's bitstring keys are ordered qubit[-1] ... qubit[0] (MSB..LSB of
    # circuit index); reverse so index i corresponds to qubit index i.
    bits = outcome[::-1]
    return {qubit: int(bits[full.find_bit(qubit).index]) for qubit in full.qubits}


def fresh_register(name: str, width: int) -> QuantumRegister:
    return QuantumRegister(width, name)
