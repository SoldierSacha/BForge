"""The rotation of the winding pack read off Fig. 1 of Singh et al. (2020).

The sheet is ``validation/audits/singh_2020.md``. Run it from the repository root with the
system Python, which has NumPy and Pillow::

    python3 -I validation/audits/singh_2020_checks/figure1_rotation.py

It renders page 5 of ``.reference/papers/optimization-of-finite-build-stellarator-coils.pdf``
(J. Plasma Phys. 86, 905860404) at 400 dpi with ``pdftoppm`` into ``output/audits/singh_2020/``,
then measures in each panel of Fig. 1:

- the blue dot (the single-filament coil, the centre of the pack),
- the dark grey filament at the end of the line r_f,
- the red arrows n-hat and b-hat,
- in panel (b), the four corners of the rotated rectangle.

It prints the angles on the page, in degrees, counter-clockwise positive and measured from
the page horizontal, the lengths in pixels, and the handedness that Eq. (3.4) gives the
drawn axes. It takes nothing from ``bforge``.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = (
    REPOSITORY_ROOT / ".reference" / "papers" / "optimization-of-finite-build-stellarator-coils.pdf"
)
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "singh_2020"
RENDER_PREFIX = OUTPUT_DIRECTORY / "singh_page5_400dpi"

# Fig. 1 occupies the top of the page; this crop, in pixels, holds both panels and no text.
CROP_TOP, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT = 300, 1340, 450, 2550
# Column of the crop between panel (a) and panel (b).
PANEL_SPLIT = 945


def render_figure() -> np.ndarray:
    """Return the crop of Fig. 1 from page 5 rendered at 400 dpi, as RGB integers."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdftoppm", "-r", "400", "-f", "5", "-l", "5", "-png", str(PDF_PATH), str(RENDER_PREFIX)],
        check=True,
    )
    png_path = sorted(OUTPUT_DIRECTORY.glob("singh_page5_400dpi*.png"))[0]
    page = np.asarray(Image.open(png_path).convert("RGB")).astype(int)
    return page[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT]


def colour_masks(figure: np.ndarray) -> dict[str, np.ndarray]:
    """Return the masks of the blue, red, grey and dark pixels of the figure."""
    red, green, blue = figure[..., 0], figure[..., 1], figure[..., 2]
    return {
        "blue": (blue - red > 40) & (blue > 120) & (red < 120),
        "red": (red > 150) & (green < 90) & (blue < 90),
        "grey": (red > 85) & (red < 135) & (abs(red - green) < 12) & (abs(green - blue) < 12),
        "dark": (red < 110) & (green < 110) & (blue < 110) & (abs(red - blue) < 20),
    }


def centre(mask: np.ndarray) -> np.ndarray:
    """Return the mean (column, row) of the pixels of a mask."""
    rows, cols = np.indices(mask.shape)
    return np.array([cols[mask].mean(), rows[mask].mean()])


def densest(mask: np.ndarray, half: int = 12) -> np.ndarray:
    """Return the centre of the window of side 2 half + 1 that holds most pixels of a mask."""
    summed = np.pad(mask.astype(int), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    side = 2 * half + 1
    counts = (
        summed[side:, side:]
        - summed[:-side, side:]
        - summed[side:, :-side]
        + summed[:-side, :-side]
    )
    row, col = np.unravel_index(np.argmax(counts), counts.shape)
    window = np.zeros_like(mask)
    window[row : row + side, col : col + side] = True
    return centre(mask & window)


def page_angle(vector: np.ndarray) -> float:
    """Return the counter-clockwise angle on the page, in degrees, of a (column, row) vector."""
    return float(np.degrees(np.arctan2(-vector[1], vector[0])))


def arrow_angle(mask: np.ndarray, origin: np.ndarray, side: str) -> float:
    """Return the direction, in degrees, of the principal axis of the red pixels of one arrow."""
    rows, cols = np.indices(mask.shape)
    if side == "up":
        selected = mask & (rows < origin[1] - 25) & (abs(cols - origin[0]) < 25)
    else:
        selected = mask & (cols > origin[0] + 25) & (abs(rows - origin[1]) < 25)
    points = np.stack([cols[selected], rows[selected]], axis=1).astype(float)
    points -= points.mean(0)
    direction = np.linalg.svd(points, full_matrices=False)[2][0]
    if side == "up" and direction[1] > 0:
        direction = -direction
    if side == "right" and direction[0] < 0:
        direction = -direction
    return page_angle(direction)


def measure_panels(masks: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Return the dot, the filament and the angles of the arrows in each panel."""
    rows, cols = np.indices(masks["blue"].shape)
    results = {}
    for panel, in_panel in (("a", cols < PANEL_SPLIT), ("b", cols >= PANEL_SPLIT)):
        dot = centre(masks["blue"] & in_panel)
        filament = densest(masks["grey"] & in_panel & (np.hypot(cols - dot[0], rows - dot[1]) > 60))
        offset = filament - dot
        results[panel] = {
            "dot": dot,
            "filament": filament,
            "r_f_px": float(np.hypot(*offset)),
            "filament_angle_deg": page_angle(offset),
            "n_hat_angle_deg": arrow_angle(masks["red"] & in_panel, dot, "up"),
            "b_hat_angle_deg": arrow_angle(masks["red"] & in_panel, dot, "right"),
        }
    return results


def rectangle_corners(dark: np.ndarray) -> dict[str, np.ndarray]:
    """Return the corners of the rotated rectangle of panel (b): its extreme dark pixels."""
    rows, cols = np.indices(dark.shape)
    frame_b = dark & (cols >= PANEL_SPLIT) & (rows < 1000)
    corner = {}
    for name, key, sign in (
        ("top", rows, -1),
        ("bottom", rows, 1),
        ("left", cols, -1),
        ("right", cols, 1),
    ):
        values = np.where(frame_b, sign * key, -(10**9))
        index = np.unravel_index(np.argmax(values), values.shape)
        corner[name] = np.array([cols[index], rows[index]], dtype=float)
    return corner


def edge_angles(corner: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the rotation of each edge of the rectangle from its unrotated angle, in degrees."""
    return {
        "left->top (was the top edge, 0 deg)": page_angle(corner["top"] - corner["left"]),
        "bottom->right (was the bottom edge, 0 deg)": page_angle(
            corner["right"] - corner["bottom"]
        ),
        "bottom->left (was the left edge, 90 deg)": page_angle(corner["left"] - corner["bottom"])
        - 90.0,
        "right->top (was the right edge, 90 deg)": page_angle(corner["top"] - corner["right"])
        - 90.0,
    }


def main() -> None:
    """Print what each panel shows, the rotation it implies and the handedness of the axes."""
    masks = colour_masks(render_figure())
    results = measure_panels(masks)
    corner = rectangle_corners(masks["dark"])
    rectangle_centre = np.mean(list(corner.values()), axis=0)
    for panel in ("a", "b"):
        entry = results[panel]
        sys.stdout.write(
            f"panel ({panel}): b-hat at {entry['b_hat_angle_deg']:+.1f} deg, n-hat at "
            f"{entry['n_hat_angle_deg']:+.1f} deg, filament at {entry['filament_angle_deg']:.1f} "
            f"deg from the page horizontal, r_f = {entry['r_f_px']:.1f} px\n"
        )
    alpha_from_filament = results["b"]["filament_angle_deg"] - results["a"]["filament_angle_deg"]
    sys.stdout.write(
        f"alpha read from the filament, (b) minus (a): {alpha_from_filament:+.1f} deg\n"
    )
    for name, angle in edge_angles(corner).items():
        sys.stdout.write(f"rotation of rectangle edge {name}: {angle:+.1f} deg\n")
    sys.stdout.write(
        "centre of the rectangle of (b) minus the blue dot, px: "
        f"{np.round(rectangle_centre - results['b']['dot'], 1)}\n"
    )
    # Handedness. On the page take x to the right, y up, z towards the reader.
    n_hat = np.array([0.0, 1.0, 0.0])
    b_hat = np.array([1.0, 0.0, 0.0])
    # From b = t x n of Eq. (3.4), t = n x b.
    t_hat = np.cross(n_hat, b_hat)
    sys.stdout.write(
        f"Eq. (3.4) with n-hat up and b-hat right gives t-hat = {t_hat} (into the page)\n"
    )


if __name__ == "__main__":
    main()
