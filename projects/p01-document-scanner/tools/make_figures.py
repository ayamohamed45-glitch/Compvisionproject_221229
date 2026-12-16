"""Regenerate every figure in results/ that the README uses.

    python -m tools.make_figures

All inputs are the SYNTHETIC samples in data/synthetic/ (or scenes generated
the same way); each figure says so in its title.
"""

from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scanner import DocumentNotFoundError, load_image, scan_document  # noqa: E402
from scanner.enhance import enhance  # noqa: E402
from scanner.geometry import A4_RATIO, estimate_aspect_ratio, naive_aspect_ratio, order_corners  # noqa: E402
from scanner.visualize import _tile, draw_corners, stage_strip  # noqa: E402
from tools.evaluate import warp_to_page  # noqa: E402
from tools.synthetic import FOCAL_PX, FRAME_H, FRAME_W, PAGE_MM, make_scene  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "synthetic"
RESULTS = ROOT / "results"


def save_jpg(name: str, image: np.ndarray, max_width: int = 2000) -> None:
    if image.shape[1] > max_width:
        scale = max_width / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(RESULTS / name), image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("wrote", name)


def banner(text: str, width: int) -> np.ndarray:
    bar = np.full((40, width, 3), 245, np.uint8)
    cv2.putText(bar, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 1, cv2.LINE_AA)
    return bar


def figure_pipeline() -> None:
    image = load_image(SAMPLES / "synthetic_shadow.jpg")
    strip = stage_strip(image, scan_document(image), label="SYNTHETIC")
    save_jpg("pipeline_stages.jpg", strip)


def figure_hard_cases() -> None:
    tiles = []
    for condition, caption in [("busy_background", "busy background"), ("cut_corner", "corner outside frame"),
                               ("finger", "finger over a corner"), ("no_document", "no page: refused")]:
        image = load_image(SAMPLES / f"synthetic_{condition}.jpg")
        try:
            shown = draw_corners(image, scan_document(image))
        except DocumentNotFoundError:
            shown = image.copy()
            cv2.putText(shown, "REFUSED: no page found", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                        (0, 0, 220), 5, cv2.LINE_AA)
        tiles += [_tile(shown, 560, caption), np.full((594, 12, 3), 255, np.uint8)]
    row = np.hstack(tiles[:-1])
    save_jpg("hard_cases.jpg", np.vstack([banner("SYNTHETIC scenes - detected outline, method and confidence", row.shape[1]), row]))


def figure_aspect_ratio() -> None:
    """Controlled sweep: exact corners of an A4 sheet tilted by 0-60 degrees."""
    k = np.array([[FOCAL_PX, 0, FRAME_W / 2], [0, FOCAL_PX, FRAME_H / 2], [0, 0, 1]])
    w, h = PAGE_MM
    obj = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    # Up to 45 degrees: beyond that a portrait A4 sheet starts to look wider
    # than tall, and the long/short error measure stops being meaningful.
    tilts = np.arange(0, 46, 1)
    curves = {"naive edge lengths": [], "perspective, single-axis tilt (default f)": [],
              "perspective, two-axis tilt (f solved)": []}
    for tilt in tilts:
        for label, rvec in [("naive edge lengths", [tilt, 0, 0]),
                            ("perspective, single-axis tilt (default f)", [tilt, 0, 0]),
                            ("perspective, two-axis tilt (f solved)", [tilt, 15, 0])]:
            pts, _ = cv2.projectPoints(obj, np.radians(rvec), np.array([0, 0, 600.0]), k, None)
            corners = order_corners(pts.reshape(4, 2))
            if label.startswith("naive"):
                ratio = naive_aspect_ratio(corners)
            else:
                ratio, _, _ = estimate_aspect_ratio(corners, (FRAME_W, FRAME_H))
            curves[label].append(abs(max(ratio, 1 / ratio) - A4_RATIO) / A4_RATIO * 100)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    for (label, values), style in zip(curves.items(), ["-", "--", ":"]):
        ax.plot(tilts, values, style, linewidth=2, label=label)
    ax.set_xlabel("page tilt away from the camera (degrees)")
    ax.set_ylabel("aspect-ratio error vs A4 (%)")
    ax.set_title("Recovered page proportions (synthetic camera, exact corners)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "aspect_ratio_vs_tilt.png")
    plt.close(fig)
    print("wrote aspect_ratio_vs_tilt.png")


def figure_enhancement() -> None:
    scene = make_scene("hard_shadow", 1003, close_up=True)
    page = warp_to_page(scene["image"], scene["corners"])
    variants = [(page, "rectified photo"),
                (enhance(page, "gray", flatten=False), "gray, no flattening"),
                (enhance(page, "gray", flatten=True), "gray, flattened"),
                (enhance(page, "bw", flatten=False), "adaptive threshold"),
                (enhance(page, "bw", flatten=True), "flatten + threshold")]
    tiles = []
    for image, caption in variants:
        tiles += [_tile(image, 620, caption), np.full((654, 10, 3), 255, np.uint8)]
    row = np.hstack(tiles[:-1])
    save_jpg("enhancement_modes.jpg",
             np.vstack([banner("SYNTHETIC page with a hard-edged shadow, rectified with the true corners", row.shape[1]), row]))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    figure_pipeline()
    figure_hard_cases()
    figure_aspect_ratio()
    figure_enhancement()


if __name__ == "__main__":
    main()
