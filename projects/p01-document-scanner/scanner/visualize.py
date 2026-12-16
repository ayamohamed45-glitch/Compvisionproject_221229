"""Drawing helpers for showing the pipeline stages. No algorithm logic here."""

import cv2
import numpy as np

METHOD_COLORS = {"contour": (60, 180, 75), "region": (200, 130, 0),
                 "hough": (0, 140, 255), "manual": (180, 60, 200)}


def draw_corners(image: np.ndarray, result) -> np.ndarray:
    """Photo with the detected page outline, numbered corners and method label."""
    canvas = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    thickness = max(2, max(canvas.shape[:2]) // 300)
    color = METHOD_COLORS.get(result.method, (0, 0, 255))
    quad = result.corners.round().astype(np.int32)
    cv2.polylines(canvas, [quad], True, color, thickness, cv2.LINE_AA)
    for i, (x, y) in enumerate(quad):
        cv2.circle(canvas, (int(x), int(y)), thickness * 4, color, -1, cv2.LINE_AA)
        _outlined_text(canvas, "TL TR BR BL".split()[i], (int(x) + 12, int(y) - 12),
                       thickness * 0.5, color, thickness)
    label = f"{result.method}  conf {result.confidence:.2f}"
    _outlined_text(canvas, label, (20, 20 + thickness * 15), thickness * 0.6, color, thickness)
    return canvas


def _outlined_text(canvas, text, origin, scale, color, thickness):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _tile(image: np.ndarray, height: int, title: str) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    scale = height / image.shape[0]
    tile = cv2.resize(image, (max(1, round(image.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)
    banner = np.full((34, tile.shape[1], 3), 255, np.uint8)
    cv2.putText(banner, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([banner, tile])


def stage_strip(image: np.ndarray, result, height: int = 520, label: str | None = None) -> np.ndarray:
    """One image showing photo -> edges -> detected page -> rectified -> scan."""
    tiles = [
        _tile(image, height, "1. input photo" + (f" ({label})" if label else "")),
        _tile(result.stages["edges"], height, "2. Canny edges (text closed)"),
        _tile(draw_corners(image, result), height, f"3. corners: {result.method}"),
        _tile(result.warped, height, "4. homography warp"),
        _tile(result.scan, height, "5. flattened + threshold"),
    ]
    gap = np.full((height + 34, 12, 3), 255, np.uint8)
    row = []
    for tile in tiles:
        row += [tile, gap]
    return np.hstack(row[:-1])
