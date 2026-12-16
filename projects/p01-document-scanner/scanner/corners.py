"""Finding the four page corners in a photo.

Three candidate sources are used, all starting from a Canny edge map:

1. contour  - the page outline is the largest closed contour that
              simplifies to a convex quadrilateral (approxPolyDP).
2. region   - on a textured desk (wood grain, cloth) the outline merges with
              background edges, but the page is still the one large area
              with NO edges inside it; its boundary is simplified the same way.
3. hough    - when the outline is broken (a corner outside the frame, a
              finger on the edge, a page touching a similar background),
              straight page edges are still found by the Hough transform.
              Lines are split into two direction families and every
              combination of two lines per family is scored by how well
              its quadrilateral is supported by edge pixels.

Every candidate quadrilateral gets the same "edge support" score and the
same page-edge test, so the strategies are compared on equal terms and the result carries a
confidence value that the caller can report. Finally a candidate must have the
shape of a document once perspective is removed (see DOCUMENT_RATIO_RANGE).
"""

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from .geometry import estimate_aspect_ratio, order_corners, polygon_area, quad_angles_deg

WORK_SIZE = 1000          # long side (px) used for detection; corners are scaled back
MIN_AREA_FRACTION = 0.05  # a page smaller than 5% of the frame is rejected
MIN_CONFIDENCE = 0.75     # below this edge support the detection is not trusted
MIN_SIDE_SUPPORT = 0.5    # every visible side must be at least half on edges
# Long/short side ratio, after perspective removal, that a detected outline may
# have. It spans US Letter (1.29), A4 (1.41), ID-1 cards (1.59) and US Legal
# (1.65) with a margin for measurement error. Added after real photos of a
# page on a stack of sheets gave confident outlines with ratios of 1.13 and
# 25-47 (a strip between two parallel edges). Square notes and long receipts
# are outside it and need --corners.
DOCUMENT_RATIO_RANGE = (1.2, 1.8)


class DocumentNotFoundError(RuntimeError):
    """Raised when no plausible page quadrilateral can be found."""


def document_shape_ratio(quad: np.ndarray, image_size: tuple[int, int]) -> float:
    """Long/short side ratio of the quad's real rectangle (perspective removed).

    image_size: (width, height) in px of the image the quad is given in.
    """
    ratio, _, _ = estimate_aspect_ratio(order_corners(quad), image_size)
    return max(ratio, 1 / ratio)


@dataclass
class CornerResult:
    corners: np.ndarray            # 4x2 float, TL TR BR BL, original image pixels
    method: str                    # "contour", "region", "hough" or "manual"
    confidence: float              # fraction of the outline supported by edges (0-1)
    stages: dict = field(default_factory=dict)  # intermediate images for display


def _auto_canny(gray: np.ndarray) -> np.ndarray:
    """Canny with thresholds taken from the image's own gradient strengths.

    Fixed thresholds (e.g. 50/150 from Lab 4) work for one photo and fail on
    the next. The popular "median intensity +-33%" rule is also wrong here:
    Canny compares GRADIENT magnitudes, not intensities, so on a bright scene
    that rule pushes the high threshold to 255 and a white page on a pale
    desk loses its outline. Instead the high threshold is a fraction of the
    strongest gradients actually present (99th percentile of the same
    |Gx| + |Gy| Sobel magnitude Canny uses).
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    strong = float(np.percentile(np.abs(gx) + np.abs(gy), 99))
    high = float(np.clip(0.3 * strong, 20, 400))
    return cv2.Canny(gray, 0.4 * high, high)


def edge_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grayscale -> text removal -> blur -> Canny. Returns (prepared gray, edges)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # A morphological close with a kernel larger than the letter strokes
    # paints the text over with the paper colour. Without this, Canny finds
    # thousands of text edges inside the page that compete with its outline.
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    blurred = cv2.GaussianBlur(closed, (5, 5), 0)
    edges = _auto_canny(blurred)
    # Join small gaps in the outline so findContours sees one closed shape.
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    return blurred, edges


def support_mask(edges: np.ndarray, band: int = 4) -> np.ndarray:
    """Edge map widened by `band` px, so a slightly offset outline still counts."""
    return cv2.dilate(edges, np.ones((2 * band + 1, 2 * band + 1), np.uint8)) > 0


def edge_support(quad: np.ndarray, tolerant: np.ndarray) -> float:
    """Fraction of the quadrilateral's perimeter (inside the image) lying on edges.

    tolerant: boolean mask from support_mask().
    Perimeter samples that fall outside the image are ignored, so a page with
    a corner cut off by the frame is judged on the part we can see.
    Returns 0 if any visible side is poorly supported: a real page has four
    real sides, while a wrong candidate often borrows two strong sides from
    one object and two imaginary ones.
    """
    h, w = tolerant.shape
    hits = total = 0
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        n = max(int(np.linalg.norm(q - p)), 2)
        xs = np.linspace(p[0], q[0], n).round().astype(int)
        ys = np.linspace(p[1], q[1], n).round().astype(int)
        inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        side_hits = tolerant[ys[inside], xs[inside]].sum()
        if inside.sum() > 0.25 * n and side_hits < MIN_SIDE_SUPPORT * inside.sum():
            return 0.0
        total += inside.sum()
        hits += side_hits
    # If most of the outline is outside the frame we cannot judge it.
    perimeter = sum(np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4))
    if total < 0.5 * perimeter:
        return 0.0
    return float(hits / max(total, 1))


def _sample(gray: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear intensity at float positions (points outside are clamped)."""
    h, w = gray.shape
    x = np.clip(pts[:, 0], 0, w - 1.001)
    y = np.clip(pts[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    g = gray.astype(np.float32)
    return (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy)
            + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)


def sides_look_like_page_edges(quad: np.ndarray, gray: np.ndarray,
                               min_contrast: float = 18, min_consistency: float = 0.6,
                               min_sharpness: float = 0.45) -> bool:
    """Check that every visible side behaves like the physical edge of paper.

    Edge support alone is fooled by textured backgrounds (wood grain, cloth),
    where almost any line lies on some edge pixels, and by shadow boundaries.
    Two properties separate a real page side from those:

    * consistent contrast - just inside the side the intensity differs from
      just outside, with the SAME sign along the whole side (paper brighter
      than the desk, or darker). Texture flips the sign randomly.
    * sharpness - paper ends in a step a few pixels wide, so the difference
      measured 2 px either side is already most of the difference measured
      7 px either side. A shadow boundary is a soft ramp, where the 2 px
      difference is only a small part of the 7 px one.
    """
    h, w = gray.shape
    center = quad.mean(axis=0)
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        direction = (q - p) / (np.linalg.norm(q - p) + 1e-9)
        normal = np.array([-direction[1], direction[0]])
        if np.dot(normal, (p + q) / 2 - center) < 0:
            normal = -normal  # make it point out of the page
        t = np.linspace(0.1, 0.9, 40)[:, None]
        pts = p + t * (q - p)
        visible = ((pts[:, 0] > 8) & (pts[:, 0] < w - 9) & (pts[:, 1] > 8) & (pts[:, 1] < h - 9))
        if visible.sum() < 8:
            continue  # this side is outside the frame; nothing to check
        pts = pts[visible]
        wide = _sample(gray, pts - 7 * normal) - _sample(gray, pts + 7 * normal)
        near = _sample(gray, pts - 2 * normal) - _sample(gray, pts + 2 * normal)
        typical = np.median(wide)
        if abs(typical) < min_contrast or np.median(near) / typical < min_sharpness:
            return False
        # Judge the side in 6 segments. A line that runs along the page and
        # then continues across the desk passes on average but fails on the
        # desk segments. Two failing segments are tolerated, which allows a
        # finger or a clip covering one corner.
        good = (np.sign(wide) == np.sign(typical)) & (np.abs(wide) >= min_contrast)
        segments_ok = [seg.mean() >= min_consistency for seg in np.array_split(good, 6)]
        if sum(segments_ok) < 4:
            return False
    return True


def _is_plausible(quad: np.ndarray, image_shape: tuple, allow_outside: float = 0.0) -> bool:
    """Reject shapes that cannot be a photographed page."""
    h, w = image_shape[:2]
    if polygon_area(quad) < MIN_AREA_FRACTION * w * h:
        return False
    if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return False
    angles = quad_angles_deg(quad)
    # Even at a steep viewing angle a rectangle's corners stay well away
    # from 0 and 180 degrees.
    if angles.min() < 35 or angles.max() > 145:
        return False
    margin_x, margin_y = allow_outside * w, allow_outside * h
    return bool(np.all((quad[:, 0] > -margin_x) & (quad[:, 0] < w + margin_x)
                       & (quad[:, 1] > -margin_y) & (quad[:, 1] < h + margin_y)))


def find_by_contour(edges: np.ndarray, tolerant: np.ndarray,
                    gray: np.ndarray) -> tuple[np.ndarray | None, float]:
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return _quads_from_contours(contours, edges, tolerant, gray)


def _quads_from_contours(contours, edges, tolerant, gray):
    best, best_score = None, 0.0
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        # Try a few tolerances: rounded or slightly bent page corners need
        # a looser approximation to collapse to exactly 4 points.
        for eps in (0.01, 0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(hull, eps * perimeter, True)
            if len(approx) == 4:
                # Refine before testing: the region boundary sits a few px
                # inside the real edge, which would fail the sharpness test.
                quad = refine_corners(order_corners(approx.reshape(4, 2)), edges)
                if _is_plausible(quad, edges.shape) and sides_look_like_page_edges(quad, gray):
                    score = edge_support(quad, tolerant)
                    if score > best_score:
                        best, best_score = quad, score
                break
    return best, best_score


def find_by_region(edges: np.ndarray, tolerant: np.ndarray,
                   gray: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Largest edge-free region, simplified to a quadrilateral."""
    # Grow the edges a little so thin gaps in the outline still separate
    # the page from the desk; refine_corners() later removes the inward offset.
    flat = (cv2.dilate(edges, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8)
    contours, _ = cv2.findContours(flat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _quads_from_contours(contours, edges, tolerant, gray)


def refine_corners(quad: np.ndarray, edges: np.ndarray, band: float = 8.0) -> np.ndarray:
    """Re-fit each side to the edge pixels near it and re-intersect the sides.

    approxPolyDP keeps vertices of the (pixel-quantised, dilated) contour, so
    corners are typically off by a few pixels. Fitting a line to all edge
    pixels along a side uses hundreds of points instead of one, which is
    both more accurate and less sensitive to a dent at the corner itself.
    Sides with too little edge evidence (hidden under a finger) are kept.
    """
    ys, xs = np.nonzero(edges)
    points = np.column_stack([xs, ys]).astype(np.float32)
    lines = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        length = np.linalg.norm(q - p)
        direction = (q - p) / length
        normal = np.array([-direction[1], direction[0]])
        rel = points - p
        along = rel @ direction
        across = rel @ normal
        # Stay away from the corners, where the neighbouring side's pixels are.
        near = (np.abs(across) < band) & (along > 0.1 * length) & (along < 0.9 * length)
        if near.sum() < 0.3 * length:
            lines.append((p, direction))
            continue
        vx, vy, x0, y0 = cv2.fitLine(points[near], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    refined = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        a = np.column_stack([d1, -d2])
        if abs(np.linalg.det(a)) < 1e-6:
            return quad
        t = np.linalg.solve(a, p2 - p1)
        refined.append(p1 + t[0] * d1)
    refined = np.array(refined)
    # A refinement that moves a corner a long way means it latched onto
    # something else; trust the original then.
    if np.max(np.linalg.norm(refined - quad, axis=1)) > 4 * band:
        return quad
    return refined


def _line_intersection(line_a, line_b):
    """Intersection of two lines in Hough normal form (rho, theta)."""
    (r1, t1), (r2, t2) = line_a, line_b
    a = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([r1, r2]))


def _dedupe_lines(lines, center, angle_tol=np.radians(4), offset_tol=15):
    """Keep the strongest of several almost identical Hough lines.

    Returned lines are re-expressed with a consistent normal direction and
    their signed offset from the image centre, which makes "the two outer
    lines of a family" easy to compare.
    """
    kept = []
    for rho, theta in lines:
        offset = rho - (np.cos(theta) * center[0] + np.sin(theta) * center[1])
        duplicate = False
        for k_rho, k_theta, k_offset in kept:
            d_theta = abs(theta - k_theta)
            same_dir = d_theta < angle_tol
            flipped = abs(d_theta - np.pi) < angle_tol  # same line, opposite normal
            if (same_dir and abs(offset - k_offset) < offset_tol) or \
               (flipped and abs(offset + k_offset) < offset_tol):
                duplicate = True
                break
        if not duplicate:
            kept.append((rho, theta, offset))
    return kept


def find_by_hough(edges: np.ndarray, tolerant: np.ndarray, gray: np.ndarray,
                  max_lines: int = 120) -> tuple[np.ndarray | None, float]:
    h, w = edges.shape
    thin = cv2.ximgproc.thinning(edges) if hasattr(cv2, "ximgproc") else edges
    # A low vote threshold keeps short visible sides (a corner under a finger);
    # weak texture lines are then dropped by keeping only the most-voted lines.
    # The accumulator variant is used because plain HoughLines does not
    # guarantee its output is ordered by votes.
    lines = cv2.HoughLinesWithAccumulator(thin, 1, np.pi / 180, threshold=int(0.06 * min(h, w)))
    if lines is None or len(lines) < 4:
        return None, 0.0
    lines = lines[:, 0, :]
    lines = lines[np.argsort(-lines[:, 2])][:max_lines, :2]
    lines = _dedupe_lines(lines, (w / 2, h / 2))[:24]
    if len(lines) < 4:
        return None, 0.0

    # Split into two direction families using the doubled angle, so that
    # theta = 1 deg and theta = 179 deg (both almost vertical) end up together.
    doubled = np.array([[np.cos(2 * t), np.sin(2 * t)] for _, t, _ in lines], np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3)
    _, labels, _ = cv2.kmeans(doubled, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    families = [[ln for ln, lab in zip(lines, labels.ravel()) if lab == k] for k in (0, 1)]
    if min(len(f) for f in families) < 2:
        return None, 0.0

    best, best_score = None, 0.0
    for a1, a2 in combinations(families[0], 2):
        for b1, b2 in combinations(families[1], 2):
            pts = [_line_intersection(a[:2], b[:2]) for a in (a1, a2) for b in (b1, b2)]
            if any(p is None for p in pts):
                continue
            quad = order_corners(np.array(pts))
            # Up to 25% of the frame size outside the image is allowed:
            # that is exactly the cut-off-corner case this strategy is for.
            if not _is_plausible(quad, edges.shape, allow_outside=0.25):
                continue
            # Prefer well-supported AND large quadrilaterals; otherwise an
            # inner rectangle (a table on the page, a text block) can win.
            support = edge_support(quad, tolerant)
            if support == 0 or not sides_look_like_page_edges(quad, gray):
                continue
            area_frac = polygon_area(quad) / (w * h)
            score = support * area_frac ** 0.25
            if score > best_score:
                best, best_score, best_support = quad, score, support
    if best is None:
        return None, 0.0
    return best, best_support


def find_page_corners(image: np.ndarray, strategy: str = "auto") -> CornerResult:
    """Locate the page in a BGR or grayscale photo.

    strategy: "auto" (contour first; region and Hough if the contour result
              is weak), or one of "contour", "region", "hough".
    Raises DocumentNotFoundError with an explanation if nothing plausible is found.
    """
    if image is None or image.size == 0:
        raise ValueError("empty image")
    if image.ndim not in (2, 3):
        raise ValueError(f"expected a grayscale or BGR image, got shape {image.shape}")

    h, w = image.shape[:2]
    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    prepared, edges = edge_map(small)
    tolerant = support_mask(edges)
    stages = {"prepared": prepared, "edges": edges}

    candidates = []
    if strategy in ("auto", "contour"):
        quad, score = find_by_contour(edges, tolerant, prepared)
        if quad is not None:
            candidates.append(("contour", quad, score))
    contour_ok = candidates and candidates[0][2] >= 0.8
    if strategy == "region" or (strategy == "auto" and not contour_ok):
        quad, score = find_by_region(edges, tolerant, prepared)
        if quad is not None:
            candidates.append(("region", quad, score))
    if strategy == "hough" or (strategy == "auto" and not contour_ok):
        quad, score = find_by_hough(edges, tolerant, prepared)
        if quad is not None:
            candidates.append(("hough", quad, score))

    if not candidates:
        raise DocumentNotFoundError(
            "no page outline found: make sure all page edges contrast with the "
            "background, or pass the corners manually with --corners")
    low, high = DOCUMENT_RATIO_RANGE
    work_size = (small.shape[1], small.shape[0])
    ratios = [document_shape_ratio(quad, work_size) for _, quad, _ in candidates]
    document_shaped = [c for c, ratio in zip(candidates, ratios) if low <= ratio <= high]
    if not document_shaped:
        raise DocumentNotFoundError(
            f"page outline found, but its corrected shape (long/short side "
            f"{min(ratios, key=lambda r: abs(r - 1.41)):.2f}) matches no document format "
            f"({low}-{high}); refusing to guess. Pass the corners manually with --corners")
    method, quad, score = max(document_shaped, key=lambda c: c[2])
    if score < MIN_CONFIDENCE:
        raise DocumentNotFoundError(
            f"best page candidate has weak edge support ({score:.2f} < {MIN_CONFIDENCE}); "
            "refusing to guess. Try a plainer background or pass --corners")
    quad = refine_corners(quad, edges)
    return CornerResult(corners=quad / scale, method=method, confidence=score, stages=stages)
