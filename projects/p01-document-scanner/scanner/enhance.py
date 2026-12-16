"""Turning the rectified page into a clean 'scanned' look."""

import cv2
import numpy as np


def estimate_paper_background(gray: np.ndarray) -> np.ndarray:
    """Estimate how bright the bare paper would be at every pixel.

    A morphological closing (dilate, then erode by the same kernel) removes
    the thin dark text strokes, then a large median smooths what is left.
    What remains is the illumination pattern: the shadow of a hand, a lamp's
    falloff, a crease. Dilation alone also removes the text, but it pushes
    the bright side of a hard shadow edge a few pixels into the shadow; the
    pixels in that band are then "too dark" and the threshold turns the
    shadow edge into a black line. The erosion moves the edge back.
    The kernel sizes scale with the page so they stay larger than a letter.
    """
    size = max(gray.shape)
    close_k = max(3, (size // 150) | 1)
    median_k = max(21, (size // 25) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    return cv2.medianBlur(background, median_k)


def flatten_illumination(image: np.ndarray) -> np.ndarray:
    """Divide each channel by its paper background so the paper becomes
    uniformly white while the ink keeps its relative darkness."""
    channels = [image] if image.ndim == 2 else cv2.split(image)
    flat = []
    for channel in channels:
        background = estimate_paper_background(channel).astype(np.float32)
        ratio = channel.astype(np.float32) / np.maximum(background, 1.0)
        flat.append(np.clip(ratio * 255.0, 0, 255).astype(np.uint8))
    return flat[0] if image.ndim == 2 else cv2.merge(flat)


def binarize(gray: np.ndarray, block_fraction: float = 1 / 30, offset: int = 15) -> np.ndarray:
    """Adaptive (local mean) threshold, as in the catalog pipeline.

    The block is about 1/30 of the page width: large enough to contain both
    ink and paper, small enough to follow slow lighting changes. The offset
    keeps flat paper regions white instead of turning noise into speckles.
    """
    block = max(11, int(max(gray.shape) * block_fraction) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, offset)


def enhance(warped: np.ndarray, mode: str = "bw", flatten: bool = True) -> np.ndarray:
    """mode: "bw" (black and white), "gray", or "color".

    flatten=False skips the shadow-flattening step; kept so its effect can
    be measured (tools/evaluate.py).
    """
    if mode not in ("bw", "gray", "color"):
        raise ValueError(f"unknown mode {mode!r}; use bw, gray or color")
    if mode == "color":
        return flatten_illumination(warped) if flatten else warped.copy()
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    if flatten:
        gray = flatten_illumination(gray)
    if mode == "gray":
        return gray
    return binarize(gray)
