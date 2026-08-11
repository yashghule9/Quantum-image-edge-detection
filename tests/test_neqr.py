"""Tests for qsed.neqr — Sec. 2.1, reproducing the Fig. 1 / Eq. (2) example."""

import numpy as np
import pytest

from qsed.neqr import NEQRImage, decode, encode, required_qubit_widths, state_dict


def test_fig1_eq2_worked_example():
    """The paper's 2x2 image (Fig. 1) has pixel values 0, 100, 200, 255 and
    Eq. (2) gives the exact NEQR expansion:

        |I> = 1/2 ( |00000000>|00> + |01100100>|01>
                   + |11001000>|10> + |11111111>|11> )

    i.e. pixels[Y=0,X=0]=0, pixels[Y=0,X=1]=100, pixels[Y=1,X=0]=200,
    pixels[Y=1,X=1]=255, each an 8-bit (q=8) grayscale value.
    """
    image = np.array([[0, 100], [200, 255]], dtype=np.int64)
    neqr = encode(image, q=8)

    assert neqr.n == 1
    assert neqr.q == 8
    assert neqr.size == 2
    assert neqr.amplitude() == pytest.approx(0.5)

    states = state_dict(neqr)
    assert states[(0, 0)] == "00000000"
    assert states[(0, 1)] == "01100100"
    assert states[(1, 0)] == "11001000"
    assert states[(1, 1)] == "11111111"

    # Basis states are enumerated Y-major, X-minor, matching the double sum
    # order in Eq. (1)/(2).
    ordered = list(neqr.basis_states())
    assert [(y, x) for y, x, _ in ordered] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [bits for _, _, bits in ordered] == [
        "00000000",
        "01100100",
        "11001000",
        "11111111",
    ]


def test_encode_decode_round_trip():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(8, 8), dtype=np.int64)
    neqr = encode(image)
    assert neqr.n == 3
    assert neqr.q == 8
    recovered = decode(neqr)
    assert np.array_equal(recovered, image)


def test_required_qubit_widths():
    image = np.array([[0, 1], [2, 3]])
    n, q = required_qubit_widths(image)
    assert n == 1
    assert q == 2  # max value 3 -> 2 bits

    with pytest.raises(ValueError):
        required_qubit_widths(np.zeros((2, 4)))  # not square

    with pytest.raises(ValueError):
        required_qubit_widths(np.zeros((3, 3)))  # side not a power of two


def test_encode_rejects_out_of_range_q():
    image = np.array([[0, 255]])
    with pytest.raises(ValueError):
        required_qubit_widths(image)  # not square, sanity check for message
    square = np.array([[0, 255], [1, 2]])
    with pytest.raises(ValueError):
        encode(square, q=4)  # 255 needs 8 bits, not 4


def test_neqr_image_validates_shape_and_range():
    with pytest.raises(ValueError):
        NEQRImage(pixels=np.zeros((2, 3)), n=1, q=8)
    with pytest.raises(ValueError):
        NEQRImage(pixels=np.array([[0, 256]]).reshape(1, 2).astype(np.int64), n=0, q=8)
