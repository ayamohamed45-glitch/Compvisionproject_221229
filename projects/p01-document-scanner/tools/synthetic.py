"""SYNTHETIC test scenes with known ground truth.

These images are generated, not photographed. They exist so that corner
error, aspect-ratio error and binarisation quality can be measured exactly,
which is impossible on real photos without hand annotation. They are always
labelled "synthetic" in file names, figures and the README.

A page (A4 proportions, generated text) is placed in 3D in front of a
pinhole camera, projected into the frame over a generated background, and
then degraded with a shadow, colour cast, blur, noise and JPEG compression.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE_W, PAGE_H = 1000, 1414          # page raster in px (A4 proportions)
PAGE_MM = (210.0, 297.0)
FRAME_W, FRAME_H = 1200, 1600        # portrait phone frame
FOCAL_PX = 1150.0                    # about a 26 mm-equivalent lens at this size

CONDITIONS = ["frontal", "tilted", "steep", "shadow", "hard_shadow", "busy_background",
              "low_contrast", "cut_corner", "finger", "no_document"]

_SENTENCES = [
    "Computer vision turns pixels into measurements we can reason about.",
    "A homography maps one plane to another using four point correspondences.",
    "Adaptive thresholding compares each pixel with its local neighbourhood.",
    "Canny edges are thin, connected and follow intensity gradients.",
    "The Hough transform lets every edge pixel vote for the lines through it.",
    "Shadows change the brightness of paper but not the ratio of ink to paper.",
    "Lecture notes, forms and receipts are all flat rectangles in disguise.",
    "Perspective makes the far edge of a page look shorter than the near edge.",
]


def _font(size: int):
    # load_default(size) ships with Pillow, so pages render identically everywhere.
    return ImageFont.load_default(size=size)


def make_page(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Render a text page. Returns (BGR page, boolean ink mask, text lines)."""
    paper = int(rng.integers(238, 252))
    canvas = Image.new("L", (PAGE_W, PAGE_H), 0)  # ink drawn as 255 on a mask
    draw = ImageDraw.Draw(canvas)
    title = "CSE381 - Lecture Notes"
    draw.text((80, 70), title, fill=255, font=_font(52))
    text_lines = [title]
    y = 170
    while y < PAGE_H - 260:
        line = " ".join(rng.choice(_SENTENCES, 1)[0].split()[: int(rng.integers(6, 12))])
        draw.text((80, y), line, fill=255, font=_font(30))
        text_lines.append(line)
        y += int(rng.integers(44, 60))
        if rng.random() < 0.12:
            y += 30  # paragraph break
    # A small table near the bottom gives long straight lines inside the page,
    # which is a realistic distractor for the Hough strategy.
    top = PAGE_H - 230
    draw.rectangle((80, top, PAGE_W - 80, top + 150), outline=255, width=3)
    for x in (360, 640):
        draw.line((x, top, x, top + 150), fill=255, width=3)
    draw.line((80, top + 50, PAGE_W - 80, top + 50), fill=255, width=3)

    ink = np.array(canvas) > 127
    page = np.full((PAGE_H, PAGE_W, 3), paper, np.uint8)
    ink_color = np.array([40, 30, 25]) + rng.integers(0, 25, 3)
    page[ink] = ink_color
    return page, ink, text_lines


def make_background(kind: str, rng: np.random.Generator) -> np.ndarray:
    h, w = FRAME_H, FRAME_W
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "wood":
        grain = np.sin(xx / 9.0 + 6 * np.sin(yy / 140.0)) * 0.5 + 0.5
        base = np.array([45, 85, 140], np.float32)  # brown in BGR
        bg = base * (0.75 + 0.35 * grain[..., None])
    elif kind == "cloth":
        pattern = ((xx // 40 + yy // 40) % 2)[..., None]
        bg = np.where(pattern > 0, [150, 60, 40], [200, 180, 150]).astype(np.float32)
    elif kind == "light":
        bg = np.full((h, w, 3), 205, np.float32)  # pale desk: low contrast with paper
    elif kind == "clutter":
        bg = np.full((h, w, 3), 90, np.float32)
        for _ in range(25):
            color = rng.integers(20, 235, 3).tolist()
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            if rng.random() < 0.5:
                cv2.rectangle(bg, (x, y), (x + int(rng.integers(40, 300)), y + int(rng.integers(40, 300))), color, -1)
            else:
                cv2.circle(bg, (x, y), int(rng.integers(20, 120)), color, -1)
    else:  # plain dark desk
        bg = np.full((h, w, 3), 60, np.float32)
    bg += rng.normal(0, 6, bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _project_page(rx, ry, rz, distance, shift) -> np.ndarray:
    """Image positions (TL, TR, BR, BL) of the page corners for a camera pose."""
    w, h = PAGE_MM
    obj = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                    [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float64)
    rvec = np.radians([rx, ry, rz]).astype(np.float64)
    tvec = np.array([shift[0], shift[1], distance], np.float64)
    k = np.array([[FOCAL_PX, 0, FRAME_W / 2], [0, FOCAL_PX, FRAME_H / 2], [0, 0, 1]])
    pts, _ = cv2.projectPoints(obj, rvec, tvec, k, None)
    return pts.reshape(4, 2)


def _random_pose(condition: str, rng: np.random.Generator):
    if condition == "frontal":
        return rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(-8, 8)
    if condition == "steep":
        return rng.choice([-1, 1]) * rng.uniform(35, 50), rng.uniform(-25, 25), rng.uniform(-15, 15)
    return rng.uniform(-30, 30), rng.uniform(-25, 25), rng.uniform(-20, 20)


def make_scene(condition: str, seed: int, close_up: bool = False) -> dict:
    """Generate one synthetic photo.

    close_up=True places the page so it fills most of the frame, the way a
    page is photographed when the text matters (used for the OCR test).

    Returns a dict with: image (BGR), corners (4x2 TL TR BR BL in page
    order, or None for "no_document"), page (clean page), ink (mask),
    condition, seed, focal_px, true_ratio (long/short side of the page).
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition}")
    rng = np.random.default_rng(seed)
    background_kind = {"busy_background": rng.choice(["wood", "cloth", "clutter"]),
                       "low_contrast": "light"}.get(condition, rng.choice(["dark", "wood"]))
    frame = make_background(background_kind, rng).astype(np.float32)
    page, ink, text_lines = make_page(rng)

    corners = None
    if condition != "no_document":
        for attempt in range(1000):
            if attempt % 50 == 0:
                # Some poses cannot leave exactly one corner outside the frame; draw a new pose.
                rx, ry, rz = _random_pose(condition, rng)
            distance = rng.uniform(330, 370) if close_up else rng.uniform(520, 650)
            shift = rng.uniform(-15, 15, 2) if close_up else rng.uniform(-40, 40, 2)
            if condition == "cut_corner":
                # Push the page towards one corner so exactly one page corner leaves the frame.
                shift = np.array([rng.choice([-1, 1]) * rng.uniform(70, 110),
                                  rng.choice([-1, 1]) * rng.uniform(110, 160)])
                distance = rng.uniform(470, 540)
            corners = _project_page(rx, ry, rz, distance, shift)
            inside = ((corners[:, 0] >= 0) & (corners[:, 0] < FRAME_W)
                      & (corners[:, 1] >= 0) & (corners[:, 1] < FRAME_H))
            if (condition == "cut_corner" and inside.sum() == 3) or \
               (condition != "cut_corner" and inside.all()):
                break
        else:
            raise RuntimeError("could not place page; try another seed")

        src = np.array([[0, 0], [PAGE_W - 1, 0], [PAGE_W - 1, PAGE_H - 1], [0, PAGE_H - 1]], np.float32)
        homography = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
        warped = cv2.warpPerspective(page, homography, (FRAME_W, FRAME_H), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), homography, (FRAME_W, FRAME_H))
        alpha = (cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0)[..., None]
        frame = frame * (1 - alpha) + warped.astype(np.float32) * alpha

    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    # Uneven lighting: a soft gradient across the frame, as from one window or lamp.
    angle = rng.uniform(0, 2 * np.pi)
    gradient = (np.cos(angle) * xx / FRAME_W + np.sin(angle) * yy / FRAME_H)
    frame *= (0.85 + 0.2 * (gradient - gradient.min()) / np.ptp(gradient))[..., None]

    if condition in ("shadow", "hard_shadow"):
        # A hand/phone shadow: a large polygon that darkens part of the page.
        # Soft when the occluder is far from the page, nearly sharp when the
        # phone or hand is close to it.
        pts = np.array([[rng.uniform(0, FRAME_W), rng.uniform(0, FRAME_H)] for _ in range(5)], np.int32)
        shadow = np.zeros((FRAME_H, FRAME_W), np.float32)
        cv2.fillPoly(shadow, [cv2.convexHull(pts)], 1.0)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 25 if condition == "shadow" else 3)
        frame *= (1 - rng.uniform(0.35, 0.55) * shadow)[..., None]

    if condition == "finger" and corners is not None:
        # A skin-coloured blob covering one page corner, as when holding the page.
        corner = corners[int(rng.integers(0, 4))]
        center = (int(corner[0]), int(corner[1]))
        cv2.ellipse(frame, center, (75, 130), rng.uniform(0, 180), 0, 360, (120, 150, 200), -1)

    # Warm or cool colour cast (indoor lamp vs shade).
    frame *= np.array([rng.uniform(0.85, 1.05), 1.0, rng.uniform(0.95, 1.12)], np.float32)
    frame = cv2.GaussianBlur(frame, (0, 0), rng.uniform(0.6, 1.2))
    frame += rng.normal(0, 3, frame.shape)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)

    return {"image": frame, "corners": corners, "page": page, "ink": ink, "text": text_lines,
            "condition": condition, "seed": seed, "focal_px": FOCAL_PX,
            "true_ratio": PAGE_MM[1] / PAGE_MM[0]}
