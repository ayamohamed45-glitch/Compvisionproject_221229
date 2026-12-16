"""Warping the detected page into a flat, correctly proportioned scan."""

import cv2
import numpy as np

from .geometry import estimate_aspect_ratio, homography_from_points, snap_ratio


def output_size(corners: np.ndarray, ratio: float) -> tuple[int, int]:
    """Output (width, height) in px for a width/height ratio.

    The height is taken from the longer of the two vertical page edges, so
    the scan keeps roughly the resolution the photo actually had and does
    not invent detail by upsampling a lot.
    """
    tl, tr, br, bl = corners
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    height = max(int(round(height)), 32)
    return max(int(round(height * ratio)), 32), height


def rectify(image: np.ndarray, corners: np.ndarray, paper: str = "auto",
            focal_px: float | None = None) -> tuple[np.ndarray, dict]:
    """Warp the quadrilateral `corners` (TL, TR, BR, BL) to a rectangle.

    paper: "auto" uses the aspect ratio recovered from perspective;
           "a4" / "id-card" force the known ratio (orientation is kept).
    Returns the warped image and a dict describing the geometry used.
    """
    h, w = image.shape[:2]
    ratio, focal, focal_source = estimate_aspect_ratio(corners, (w, h), focal_px)
    measured_ratio = ratio
    if paper != "auto":
        ratio = snap_ratio(ratio, paper)

    out_w, out_h = output_size(corners, ratio)
    target = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float64)
    homography = homography_from_points(corners, target)
    warped = cv2.warpPerspective(image, homography, (out_w, out_h),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    info = {
        "measured_ratio": measured_ratio,   # width / height from perspective
        "used_ratio": ratio,
        "focal_px": focal,
        "focal_source": focal_source,
        "homography": homography,
        "size": (out_w, out_h),
    }
    return warped, info
