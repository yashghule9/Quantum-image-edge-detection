"""Tests for qsed.complexity — Sec. 4.1, Table 2."""

from qsed.complexity import (
    TOFFOLI_COMPLEXITY,
    chetia_four_direction_complexity,
    classical_sobel_complexity,
    comparison_table,
    fan_two_direction_complexity,
    mcx_complexity,
    our_complexity,
    step1_neqr_preparation,
    total_complexity,
)


def test_mcx_base_cases():
    assert mcx_complexity(0) == 1  # NOT
    assert mcx_complexity(1) == 1  # CNOT
    assert mcx_complexity(2) == TOFFOLI_COMPLEXITY == 5


def test_mcx_generalized_formula():
    # n-1=3 controls -> n=4 total qubits -> 10*4-9=31
    assert mcx_complexity(3) == 31
    assert mcx_complexity(4) == 41


def test_total_complexity_matches_sum_of_steps_without_preparation():
    n, q = 9, 8
    total = total_complexity(n, q)
    assert total == (n**2) + (n + q**2) + (n**2) + n + (n**2)


def test_total_complexity_with_preparation_includes_step1():
    n, q = 9, 8
    without = total_complexity(n, q, include_preparation=False)
    with_prep = total_complexity(n, q, include_preparation=True)
    assert with_prep - without == step1_neqr_preparation(n, q)
    assert step1_neqr_preparation(n, q) == q * n * (2 ** (2 * n))


def test_our_scheme_beats_baselines_for_a_512x512_8bit_image():
    """n=9 (2^9=512), q=8 (256 gray levels) -- the paper's own Sec 4.2
    experimental setup."""
    n, q = 9, 8
    ours = our_complexity(n, q)
    assert ours < fan_two_direction_complexity(n, q)
    assert ours < chetia_four_direction_complexity(n, q)
    assert ours < classical_sobel_complexity(n)


def test_comparison_table_rows_and_directions():
    rows = comparison_table(9, 8)
    by_algorithm = {row["algorithm"]: row for row in rows}
    assert by_algorithm["Our scheme"]["directions"] == "8"
    assert by_algorithm["Fan [23]"]["directions"] == "2"
    assert by_algorithm["R.Chetia [28]"]["directions"] == "4"
    assert by_algorithm["Sobel [29, 39, 40]"]["directions"] == "2/4/8"
    assert by_algorithm["Our scheme"]["complexity"] == our_complexity(9, 8)
