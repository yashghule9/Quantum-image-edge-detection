"""Sec. 4.2 benchmark: reproduces the qualitative Fig. 20 comparison grid
(original / two-direction / four-direction / eight-direction) and a
Table-3-style MSE report, on scikit-image sample images.

Two documented departures from the paper, both explained in
docs/PAPER_MAPPING.md's Limitations section:

  1. Test images. The paper uses Lena/Cameraman/Livingroom/House/Pirate;
     Lena in particular is commonly excluded from modern software
     distributions for licensing/ethical reasons. This script substitutes
     five scikit-image-bundled, freely redistributable, natively 512x512
     grayscale-or-convertible images instead (see TEST_IMAGES below).

  2. The MSE reference. Eq. (16) defines MSE between any two same-size
     images Q, R, but the paper's Table 3 does not fully specify what R is
     for its "fewer false edges -> smaller MSE" comparison in the text
     available to this implementation. Here R is the edge map produced by
     scikit-image's Canny detector on the same image, with all edge maps
     scaled to {0, 255} before differencing -- a reasonable, reproducible
     proxy "reference edge map" that makes the three algorithms'
     relative MSE ordering meaningful, not a verbatim reproduction of the
     paper's own (unrecoverable from the source text) methodology.

Usage: python experiments/run_benchmark.py
Outputs (in experiments/results/, created if needed):
  - <name>_comparison.png   per-image Fig. 20-style row: original / 2-dir /
                            4-dir / 8-dir edge maps.
  - mse_report.md           Table-3-style MSE comparison.
  - mse_report.csv          same data, machine-readable.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import color, data, feature

from qsed import gradient, masks, pipeline
from qsed.baselines import four_direction, two_direction
from qsed.metrics import mse

RESULTS_DIR = Path(__file__).parent / "results"

# name -> loader returning a 512x512 array (grayscale or [0,1]/[0,255] as-is;
# normalized to uint8-range int64 by `load_image`).
TEST_IMAGES = {
    "Cameraman": lambda: data.camera(),
    "Lena_substitute_Astronaut": lambda: color.rgb2gray(data.astronaut()) * 255,
    "House_substitute_Brick": lambda: data.brick(),
    "Pirate_substitute_Moon": lambda: data.moon(),
    "Livingroom_substitute_IHC": lambda: color.rgb2gray(data.immunohistochemistry()) * 255,
}


def load_image(loader) -> np.ndarray:
    img = np.asarray(loader()).astype(np.float64)
    img = np.clip(np.round(img), 0, 255).astype(np.int64)
    if img.shape != (512, 512):
        raise ValueError(f"expected a 512x512 image, got {img.shape}")
    return img


def pick_threshold(pixels: np.ndarray, directions: tuple[str, ...]) -> float:
    """No fixed T_H is given in the paper's Sec. 4.2 text either; use the
    90th percentile of that direction set's own gradient magnitude, a
    simple, image-adaptive, documented choice."""
    g, _ = gradient.gradient_magnitude(pixels, directions)
    return float(np.percentile(g, 90))


def reference_edge_map(pixels: np.ndarray) -> np.ndarray:
    canny = feature.canny(pixels.astype(np.float64) / 255.0)
    return (canny.astype(np.int64)) * 255


def run_one(name: str, pixels: np.ndarray) -> dict:
    two = two_direction.detect_edges(pixels, pick_threshold(pixels, two_direction.DIRECTIONS)) * 255
    four = four_direction.detect_edges(pixels, pick_threshold(pixels, four_direction.DIRECTIONS)) * 255
    eight = pipeline.detect_edges(pixels, pick_threshold(pixels, masks.DIRECTIONS)) * 255

    ref = reference_edge_map(pixels)
    mse_two = mse(two, ref)
    mse_four = mse(four, ref)
    mse_eight = mse(eight, ref)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, img, title in zip(
        axes, [pixels, two, four, eight], ["Original", "Two-direction", "Four-direction", "Eight-direction (ours)"]
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{name}_comparison.png", dpi=120)
    plt.close(fig)

    return {
        "image": name,
        "mse_two_direction": mse_two,
        "mse_four_direction": mse_four,
        "mse_eight_direction_ours": mse_eight,
    }


def main() -> None:
    rows = []
    for name, loader in TEST_IMAGES.items():
        print(f"Running {name} ...")
        pixels = load_image(loader)
        rows.append(run_one(name, pixels))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "mse_report.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = RESULTS_DIR / "mse_report.md"
    with md_path.open("w") as f:
        f.write("# MSE comparison (Table 3 style)\n\n")
        f.write(
            "MSE is computed against a Canny-detector reference edge map "
            "(see module docstring for why); lower is better.\n\n"
        )
        f.write("| Input image | Two-direction | Four-direction | Eight-direction (ours) |\n")
        f.write("|---|---|---|---|\n")
        for row in rows:
            f.write(
                f"| {row['image']} | {row['mse_two_direction']:.2f} | "
                f"{row['mse_four_direction']:.2f} | {row['mse_eight_direction_ours']:.2f} |\n"
            )

    print(f"\nWrote {csv_path} and {md_path}")
    print(f"Comparison images in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
