"""Novel Enhanced Quantum Representation (NEQR) — paper Sec. 2.1, Eq. (1)-(2).

NEQR represents a 2^n x 2^n grayscale image (gray range [0, 2^q - 1]) as the
equal-superposition state

    |I> = 1/2^n * sum_{Y=0}^{2^n-1} sum_{X=0}^{2^n-1} |C_YX> |Y> |X>

where |C_YX> is the q-qubit computational-basis encoding of the grayscale
value at position (Y, X) and |Y>|X> is the n+n qubit position encoding.

Because every basis state in the superposition carries a *classical*
(non-superposed) grayscale value, the entire representation is equivalent to
a plain 2D integer array plus its (n, q) qubit-width metadata. This module
provides that array <-> "list of |C_YX>|Y>|X> basis states" round trip, and
is unit-tested against the paper's own Fig. 1 / Eq. (2) worked example.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NEQRImage:
    """A digital image together with its NEQR qubit-width metadata.

    Attributes
    ----------
    pixels : np.ndarray
        2^n x 2^n array of integers in [0, 2^q - 1], indexed as pixels[Y, X].
    n : int
        Each axis has 2^n positions, so position registers |Y>, |X> are each
        n qubits wide.
    q : int
        Grayscale registers |C_YX> are q qubits wide (gray range [0, 2^q-1]).
    """

    pixels: np.ndarray
    n: int
    q: int

    def __post_init__(self) -> None:
        size = 1 << self.n
        if self.pixels.shape != (size, size):
            raise ValueError(
                f"pixels shape {self.pixels.shape} does not match 2^n x 2^n "
                f"= {size}x{size} for n={self.n}"
            )
        if self.pixels.min() < 0 or self.pixels.max() > (1 << self.q) - 1:
            raise ValueError(
                f"pixel values must lie in [0, {(1 << self.q) - 1}] for q={self.q}"
            )

    @property
    def size(self) -> int:
        """Side length 2^n of the (square) image."""
        return 1 << self.n

    def basis_states(self):
        """Yield (Y, X, C_YX_bitstring) for every term of Eq. (1), in the
        same Y-major, X-minor order as the double sum.

        C_YX_bitstring is the MSB-first q-bit string |C^{q-1}...C^1 C^0>.
        """
        for y in range(self.size):
            for x in range(self.size):
                bits = format(int(self.pixels[y, x]), f"0{self.q}b")
                yield y, x, bits

    def amplitude(self) -> float:
        """The (real, equal) amplitude 1/2^n shared by every basis state."""
        return 1.0 / self.size


def required_qubit_widths(image: np.ndarray) -> tuple[int, int]:
    """Compute the minimal (n, q) NEQR qubit widths for a square image array.

    n such that image.shape == (2^n, 2^n); q such that all pixel values fit
    in [0, 2^q - 1] (q >= 1).
    """
    h, w = image.shape
    if h != w:
        raise ValueError(f"NEQR requires a square 2^n x 2^n image, got shape {image.shape}")
    n = int(round(np.log2(h)))
    if (1 << n) != h:
        raise ValueError(f"image side length {h} is not a power of two")
    max_val = int(image.max()) if image.size else 0
    q = max(1, max_val.bit_length())
    return n, q


def encode(image: np.ndarray, q: int | None = None) -> NEQRImage:
    """Encode a classical 2^n x 2^n grayscale array as an NEQR image (Eq. 1).

    Parameters
    ----------
    image : np.ndarray
        2D array of non-negative integers, side length a power of two.
    q : int, optional
        Grayscale qubit width. If omitted, the minimal width that fits the
        image's maximum value is used (matching the paper's q=8 for
        conventional 0-255 grayscale images).
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("image must be 2D")
    n, min_q = required_qubit_widths(image)
    if q is None:
        q = min_q
    elif q < min_q:
        raise ValueError(f"q={q} is too small to represent max pixel value {image.max()}")
    return NEQRImage(pixels=image.astype(np.int64), n=n, q=q)


def decode(neqr_image: NEQRImage) -> np.ndarray:
    """Recover the classical grayscale array from an NEQR image (inverse of
    `encode`; in the paper this corresponds to measuring |I> and reading off
    each C_YX bitstring — with NEQR's basis-state encoding, measurement in
    the computational basis recovers exact values from a single sample per
    pixel, which is the property Sec. 1 credits NEQR/NCQI/QIRHSI with)."""
    return neqr_image.pixels.copy()


def state_dict(neqr_image: NEQRImage) -> dict[tuple[int, int], str]:
    """Return {(Y, X): C_YX bitstring} for every basis state, for easy
    comparison against a worked example such as Eq. (2)."""
    return {(y, x): bits for y, x, bits in neqr_image.basis_states()}
