"""qsed — reference implementation of

Liu, W. & Wang, L. "Quantum image edge detection based on eight-direction
Sobel operator for NEQR." arXiv:2310.03037 (2023).

See docs/PAPER_MAPPING.md for a section/equation/figure -> code map.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("qsed")
except _metadata.PackageNotFoundError:  # pragma: no cover - not installed
    __version__ = "0.1.0"
