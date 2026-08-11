"""Tests for the Sec. 3.1 basic quantum operation circuits: each circuit is
checked against plain integer arithmetic (see qsed.ops._sim for why this is
a valid and complete correctness check for these modules)."""

import itertools

import pytest

from qsed.ops import absolute_value as av_mod
from qsed.ops import comparator as qc_mod
from qsed.ops import complement as ca_mod
from qsed.ops import copy as copy_mod
from qsed.ops import cyclic_shift as ct_mod
from qsed.ops import doubler as do_mod
from qsed.ops.adder import add, classical_add


# ---------------------------------------------------------------- QC ----
@pytest.mark.parametrize("n", [2, 3])
def test_comparator_exhaustive(n):
    for a_val, b_val in itertools.product(range(1 << n), repeat=2):
        c1, c0 = qc_mod.compare(a_val, b_val, n)
        assert (c1, c0) == qc_mod.classical_compare(a_val, b_val)


# ---------------------------------------------------------------- CT ----
@pytest.mark.parametrize("n", [2, 3, 4])
def test_cyclic_shift_plus_minus_one(n):
    for y_val in range(1 << n):
        assert ct_mod.shift(y_val, n, +1) == ct_mod.classical_shift(y_val, n, +1)
        assert ct_mod.shift(y_val, n, -1) == ct_mod.classical_shift(y_val, n, -1)


def test_cyclic_shift_wraps_mod_2n():
    n = 3
    assert ct_mod.shift((1 << n) - 1, n, +1) == 0
    assert ct_mod.shift(0, n, -1) == (1 << n) - 1


# ---------------------------------------------------------------- PA ----
@pytest.mark.parametrize("n", [2, 3, 4])
def test_adder_exhaustive(n):
    for a_val, b_val in itertools.product(range(1 << n), repeat=2):
        assert add(a_val, b_val, n) == classical_add(a_val, b_val, n)


# ---------------------------------------------------------------- CA ----
@pytest.mark.parametrize("n", [2, 3])
def test_complement_exhaustive(n):
    for x_val in range(1 << (n + 1)):
        got = ca_mod.complement(x_val, n)
        want = ca_mod.classical_complement(x_val, n)
        assert got == want


def test_complement_is_self_inverse():
    n = 3
    for x_val in range(1 << (n + 1)):
        once = ca_mod.classical_complement(x_val, n)
        twice = ca_mod.classical_complement(once, n)
        assert twice == x_val


# ---------------------------------------------------------------- DO ----
@pytest.mark.parametrize("n", [2, 3, 4])
def test_doubler_exhaustive(n):
    for x_val in range(1 << n):
        assert do_mod.double(x_val, n) == do_mod.classical_double(x_val)


# -------------------------------------------------------------- Copy ----
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_copy_exhaustive(n):
    for x_val in range(1 << n):
        assert copy_mod.copy(x_val, n) == x_val


# ---------------------------------------------------------------- AV ----
# n=3 already means a 20-qubit statevector simulation per (a,b) pair, so
# it's exhaustive for the cheap widths and randomly sampled (still checked
# against the exact classical reference) at n=3 to keep the suite fast.
@pytest.mark.parametrize("n", [1, 2])
def test_absolute_value_exhaustive(n):
    for a_val, b_val in itertools.product(range(1 << n), repeat=2):
        got = av_mod.absolute_value(a_val, b_val, n)
        want = av_mod.classical_absolute_value(a_val, b_val)
        assert got == want, f"AV({a_val},{b_val},n={n}) = {got}, expected {want}"


def test_absolute_value_sampled_n3():
    import random

    rng = random.Random(0)
    n = 3
    pairs = {(rng.randrange(1 << n), rng.randrange(1 << n)) for _ in range(12)}
    for a_val, b_val in pairs:
        got = av_mod.absolute_value(a_val, b_val, n)
        want = av_mod.classical_absolute_value(a_val, b_val)
        assert got == want, f"AV({a_val},{b_val},n={n}) = {got}, expected {want}"
