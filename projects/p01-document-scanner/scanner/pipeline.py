"""The full scan: corners -> homography -> warp -> enhancement."""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .corners import CornerResult, find_page_corners
from .enhance import enhance
from .geometry import order_corners
from .rectify import rectify


@dataclass
class ScanResult:
    scan: np.ndarray               # final enhanced page
    warped: np.ndarray             # rectified page before enhancement
    corners: np.ndarray            # 4x2, TL TR BR BL, original pixels
    method: str                    # how the corners were found
    confidence: float
    geometry: dict
    stages: dict = field(default_factory=dict)


def load_image(path: str | Path) -> np.ndarray:
    """Read an image, failing with a clear message instead of returning None."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return image


def scan_document(image: np.ndarray, mode: str = "bw", paper: str = "auto",
                  corners: np.ndarray | None = None, strategy: str = "auto",
                  focal_px: float | None = None, flatten: bool = True) -> ScanResult:
    """Scan one photo. Pass `corners` (any order) to skip detection."""
    if image is None or image.size == 0:
        raise ValueError("empty image")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if corners is not None:
        found = CornerResult(order_corners(corners), "manual", 1.0)
    else:
        found = find_page_corners(image, strategy=strategy)

    warped, geometry = rectify(image, found.corners, paper=paper, focal_px=focal_px)
    # Trim a thin margin: a corner estimate one or two pixels outside the
    # paper puts a dark strip of desk along the border of the scan.
    trim = max(2, round(0.008 * min(warped.shape[:2])))
    warped = warped[trim:-trim, trim:-trim]
    scan = enhance(warped, mode=mode, flatten=flatten)
    stages = dict(found.stages)
    stages["warped"] = warped
    stages["scan"] = scan
    return ScanResult(scan, warped, found.corners, found.method, found.confidence, geometry, stages)
