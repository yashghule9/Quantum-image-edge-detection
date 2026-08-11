"""Circuit complexity analysis — paper Sec. 4.1, Table 2.

Gate-level primitives (as literally stated in Sec. 4.1):
  - NOT / CNOT gate complexity := 1.
  - Toffoli gate (2 controls) decomposes into five 2-qubit gates -> complexity 5.
  - A C_{n-1}(x) gate (a multi-controlled X with n-1 control qubits, n
    qubits total) decomposes into 2(n-1) Toffoli gates + 1 CNOT gate, for a
    complexity of 2(n-1)*5 + 1 = 10n - 9. This decomposition is for
    genuinely multi-controlled gates (n-1 > 2 controls); the n-1 in {0,1,2}
    cases are just NOT/CNOT/Toffoli directly, not derived from this formula.

Per-step and total complexity for a 2^n x 2^n, q-bit-grayscale NEQR image
(Sec. 4.1's six steps, culminating in the paper's O(n^2 + q^2) headline
result and Table 2's cross-algorithm comparison) are reproduced below as
plain functions of (n, q), evaluating the same O(...) expressions the paper
gives (these are asymptotic/big-O formulas exactly as stated in the paper,
not exact literal gate tallies).
"""

from __future__ import annotations

NOT_COMPLEXITY = 1
CNOT_COMPLEXITY = 1
TOFFOLI_COMPLEXITY = 5


def mcx_complexity(num_controls: int) -> int:
    """Complexity of an X gate with `num_controls` control qubits.
    0 -> NOT, 1 -> CNOT, 2 -> Toffoli (5); for num_controls > 2, the
    paper's C_{n-1}(x) decomposition (n = num_controls + 1 qubits total)
    gives 10n - 9."""
    if num_controls < 0:
        raise ValueError("num_controls must be >= 0")
    if num_controls == 0:
        return NOT_COMPLEXITY
    if num_controls == 1:
        return CNOT_COMPLEXITY
    if num_controls == 2:
        return TOFFOLI_COMPLEXITY
    n = num_controls + 1
    return 10 * n - 9


# ------------------------------------------------------------- per-step O(...) ----

def step1_neqr_preparation(n: int, q: int) -> int:
    """Step 1, NEQR image preparation: O(q * n * 2^(2n))."""
    return q * n * (2 ** (2 * n))


def step2_shift_transformation(n: int) -> int:
    """Step 2, quantum image set cyclic shift: O(n^2)."""
    return n**2


def step3_gradient_calculation(n: int, q: int) -> int:
    """Step 3, gradient calculation (Sobel in eight directions): O(n + q^2)."""
    return n + q**2


def step4_non_maximum_suppression(n: int) -> int:
    """Step 4, non-maximum suppression: O(n^2)."""
    return n**2


def step5_double_threshold(n: int) -> int:
    """Step 5, double threshold detection: O(n)."""
    return n


def step6_edge_tracking(n: int) -> int:
    """Step 6, edge tracking: O(n^2)."""
    return n**2


def total_complexity(n: int, q: int, include_preparation: bool = False) -> int:
    """Sum of Steps 2-6 -- O(n^2 + q^2) -- optionally plus Step 1's
    preparation cost (O(q n 2^(2n))); the paper excludes preparation and
    measurement from "quantum image processing" complexity proper (as do
    the other QSED papers it compares against, Table 2), so that is the
    default here too."""
    total = (
        step2_shift_transformation(n)
        + step3_gradient_calculation(n, q)
        + step4_non_maximum_suppression(n)
        + step5_double_threshold(n)
        + step6_edge_tracking(n)
    )
    if include_preparation:
        total += step1_neqr_preparation(n, q)
    return total


# --------------------------------------------------------- Table 2 comparison ----

def our_complexity(n: int, q: int) -> int:
    """This paper's O(n^2 + q^2), 8 directions."""
    return n**2 + q**2


def classical_sobel_complexity(n: int) -> int:
    """Classical Sobel edge detection: O(2^(2n)) (every pixel processed
    individually), 2/4/8 directions [29, 39, 40]."""
    return 2 ** (2 * n)


def fan_two_direction_complexity(n: int, q: int) -> int:
    """Fan et al. [23], NEQR, O(n^2 + 2^(q+4)), 2 directions."""
    return n**2 + 2 ** (q + 4)


def chetia_four_direction_complexity(n: int, q: int) -> int:
    """R. Chetia et al. [28], NEQR, O(n^2 + q^3), 4 directions."""
    return n**2 + q**3


def comparison_table(n: int, q: int) -> list[dict]:
    """Reproduce Table 2's rows (algorithm, encoding model, complexity
    value at this (n, q), directions) for the given image parameters."""
    return [
        {
            "algorithm": "Sobel [29, 39, 40]",
            "model": "-",
            "complexity": classical_sobel_complexity(n),
            "directions": "2/4/8",
        },
        {
            "algorithm": "Fan [23]",
            "model": "NEQR",
            "complexity": fan_two_direction_complexity(n, q),
            "directions": "2",
        },
        {
            "algorithm": "R.Chetia [28]",
            "model": "NEQR",
            "complexity": chetia_four_direction_complexity(n, q),
            "directions": "4",
        },
        {
            "algorithm": "Our scheme",
            "model": "NEQR",
            "complexity": our_complexity(n, q),
            "directions": "8",
        },
    ]
