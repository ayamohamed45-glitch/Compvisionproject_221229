"""Corner ordering, homography estimation and page aspect-ratio recovery."""

import numpy as np

A4_RATIO = 297.0 / 210.0          # long side / short side
ID_CARD_RATIO = 85.6 / 53.98      # ISO/IEC 7810 ID-1 card, long / short

PAPER_RATIOS = {"a4": A4_RATIO, "id-card": ID_CARD_RATIO}


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left.

    Sorting by x+y and y-x (the usual trick) fails when the page is rotated
    by about 45 degrees, because two corners then tie. Sorting by angle
    around the centroid is stable for any rotation of a convex quadrilateral.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # clockwise in image coordinates (y points down)

    # Start from the corner closest to the image origin side (smallest x+y).
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform: the 3x3 H with dst ~ H @ src, from >= 4 pairs.

    Points are normalised first (Hartley normalisation), otherwise the
    pixel-sized numbers make the linear system badly conditioned.
    The result is checked against cv2.getPerspectiveTransform in the tests.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching point pairs")

    def normaliser(pts):
        mean = pts.mean(axis=0)
        scale = np.sqrt(2) / np.mean(np.linalg.norm(pts - mean, axis=1))
        return np.array([[scale, 0, -scale * mean[0]],
                         [0, scale, -scale * mean[1]],
                         [0, 0, 1]])

    t_src, t_dst = normaliser(src), normaliser(dst)
    src_h = (t_src @ np.column_stack([src, np.ones(len(src))]).T).T
    dst_h = (t_dst @ np.column_stack([dst, np.ones(len(dst))]).T).T

    rows = []
    for (x, y, _), (u, v, _) in zip(src_h, dst_h):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    h_norm = vt[-1].reshape(3, 3)

    homography = np.linalg.inv(t_dst) @ h_norm @ t_src
    return homography / homography[2, 2]


def default_focal_px(image_size: tuple[int, int]) -> float:
    """Focal-length guess for a phone main camera.

    Most phone main cameras are about 26 mm in 35 mm-equivalent terms, and
    the long side of a 35 mm frame is 36 mm, so f is about 0.72 x the long
    side of the image in pixels. Only used when f cannot be solved and was
    not supplied from a calibration.
    """
    return 26.0 / 36.0 * max(image_size)


def estimate_aspect_ratio(corners: np.ndarray, image_size: tuple[int, int],
                          focal_px: float | None = None) -> tuple[float, float, str]:
    """Recover the true width/height ratio of a photographed rectangle.

    The naive output size (longest top/bottom edge by longest left/right
    edge) is wrong under strong perspective: a page tilted away from the
    camera looks shorter than it is. Zhang & He, "Whiteboard scanning and
    image enhancement" (2007), show that the four corners alone determine
    both the focal length and the real aspect ratio, assuming square pixels
    and a principal point at the image centre.

    corners: ordered TL, TR, BR, BL in pixels of the original photo.
    image_size: (width, height) of that photo.
    focal_px: known focal length (e.g. from the Lab 8 calibration). If not
        given, it is solved from the corners when the geometry allows it.

    Returns (width / height of the real rectangle, focal length used,
    where the focal length came from: "given", "solved" or "default").
    """
    tl, tr, br, bl = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    u0, v0 = image_size[0] / 2.0, image_size[1] / 2.0

    # Paper notation: m1 = TL, m2 = TR, m3 = BL, m4 = BR, homogeneous.
    m1, m2, m3, m4 = (np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br))
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1   # vanishing direction of the page's width
    n3 = k3 * m3 - m1   # vanishing direction of the page's height

    if focal_px is not None:
        source = "given"
    else:
        # f can only be solved when BOTH vanishing points are finite, i.e.
        # the page is tilted about both axes. "Finite" here means closer than
        # about 30 image-widths; further away the estimate is pure noise.
        scale = max(image_size)
        finite_w = abs(n2[2]) * scale / np.linalg.norm(n2[:2]) > 1 / 30
        finite_h = abs(n3[2]) * scale / np.linalg.norm(n3[:2]) > 1 / 30
        focal_px, source = default_focal_px(image_size), "default"
        if finite_w and finite_h:
            f_squared = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0
                           + n2[2] * n3[2] * u0 ** 2)
                          + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0
                             + n2[2] * n3[2] * v0 ** 2)) / (n2[2] * n3[2])
            # A negative or absurd value means noisy corners or a broken
            # principal-point assumption (e.g. a cropped photo): keep the prior.
            if f_squared > 0 and 0.3 * scale < np.sqrt(f_squared) < 5 * scale:
                focal_px, source = float(np.sqrt(f_squared)), "solved"

    # Back-project both vanishing directions through K^-1; their lengths
    # are proportional to the real side lengths.
    k_inv = np.linalg.inv(np.array([[focal_px, 0, u0], [0, focal_px, v0], [0, 0, 1]]))
    w_dir, h_dir = k_inv @ n2, k_inv @ n3
    ratio = float(np.sqrt(np.dot(w_dir, w_dir) / np.dot(h_dir, h_dir)))
    return ratio, float(focal_px), source


def naive_aspect_ratio(corners: np.ndarray) -> float:
    """Average top/bottom edge length over average left/right edge length.

    This is what most tutorial scanners use; kept for comparison.
    """
    tl, tr, br, bl = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return float(width / height)


def snap_ratio(ratio: float, paper: str) -> float:
    """Replace a measured width/height ratio by a known paper ratio,
    keeping the measured orientation (portrait or landscape)."""
    known = PAPER_RATIOS[paper]
    return known if ratio >= 1 else 1 / known


def quad_angles_deg(corners: np.ndarray) -> np.ndarray:
    """Interior angles (degrees) of an ordered quadrilateral."""
    pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    angles = []
    for i in range(4):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.array(angles)


def polygon_area(corners: np.ndarray) -> float:
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
