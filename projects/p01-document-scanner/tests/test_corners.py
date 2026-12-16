import cv2
import numpy as np
import pytest

from scanner.corners import (DocumentNotFoundError, document_shape_ratio, edge_map,
                             find_page_corners, refine_corners, sides_look_like_page_edges)
from scanner.geometry import ID_CARD_RATIO, order_corners
from tools.synthetic import make_scene

# Seeds 2000+ are separate from tuning (0-9) and evaluation (1000+).


def max_corner_error(found, truth):
    return np.linalg.norm(order_corners(found) - order_corners(truth), axis=1).max()


@pytest.mark.parametrize("condition", ["frontal", "steep", "low_contrast", "busy_background"])
def test_detects_page_in_synthetic_scenes(condition):
    scene = make_scene(condition, 2001)
    result = find_page_corners(scene["image"])
    assert max_corner_error(result.corners, scene["corners"]) < 10
    assert 0 <= result.confidence <= 1


def test_cut_off_corner_needs_hough_fallback():
    scene = make_scene("cut_corner", 2002)
    result = find_page_corners(scene["image"])
    assert result.method == "hough"
    # One true corner lies outside the frame and is still recovered.
    assert max_corner_error(result.corners, scene["corners"]) < 10


def test_contour_only_does_not_invent_a_cut_off_page():
    scene = make_scene("cut_corner", 2002)
    try:
        result = find_page_corners(scene["image"], strategy="contour")
    except DocumentNotFoundError:
        return
    assert max_corner_error(result.corners, scene["corners"]) < 10


def test_refuses_when_there_is_no_document():
    scene = make_scene("no_document", 2003)
    with pytest.raises(DocumentNotFoundError):
        find_page_corners(scene["image"])


def test_refuses_blank_image():
    with pytest.raises(DocumentNotFoundError):
        find_page_corners(np.full((600, 800, 3), 128, np.uint8))


@pytest.mark.parametrize("bad", [np.zeros((0, 0, 3), np.uint8), np.zeros((4, 4, 3, 2), np.uint8)])
def test_rejects_invalid_arrays(bad):
    with pytest.raises(ValueError):
        find_page_corners(bad)


def test_refinement_pulls_jittered_corners_back_to_the_edges():
    image = np.full((600, 800), 40, np.uint8)
    truth = np.array([[200, 100], [600, 120], [580, 500], [220, 480]], float)
    cv2.fillPoly(image, [truth.astype(np.int32)], 235)
    _, edges = edge_map(image)
    jittered = truth + np.array([[4, -3], [-3, 4], [4, 3], [-4, -3]])
    refined = refine_corners(jittered, edges)
    assert max_corner_error(refined, truth) < max_corner_error(jittered, truth)
    assert max_corner_error(refined, truth) < 2.0


def test_page_edge_test_rejects_texture_and_accepts_paper():
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 255, (600, 800)).astype(np.uint8)
    texture = cv2.GaussianBlur(texture, (0, 0), 2)
    quad = np.array([[200, 100], [600, 100], [600, 500], [200, 500]], float)
    assert not sides_look_like_page_edges(quad, texture)
    paper = np.full((600, 800), 50, np.uint8)
    cv2.rectangle(paper, (200, 100), (600, 500), 230, -1)
    assert sides_look_like_page_edges(quad, paper)


def white_rectangle_on_dark(width_px: int, height_px: int) -> np.ndarray:
    image = np.full((750, 1000, 3), 60, np.uint8)
    left, top = (1000 - width_px) // 2, (750 - height_px) // 2
    image[top:top + height_px, left:left + width_px] = 235
    return image


def test_document_shape_ratio_of_frontal_rectangles():
    a4 = np.float32([[100, 100], [400, 100], [400, 524], [100, 524]])
    assert document_shape_ratio(a4, (1000, 750)) == pytest.approx(1.414, abs=0.01)
    strip = np.float32([[100, 100], [900, 100], [900, 140], [100, 140]])
    assert document_shape_ratio(strip, (1000, 750)) > 10


@pytest.mark.parametrize("width_px, height_px", [(800, 60), (500, 500)])
def test_outline_without_document_shape_is_refused(width_px, height_px):
    # A clean, well-supported outline that is a strip or a square must be
    # refused, not rectified (real photos gave strips with ratio 25-47).
    with pytest.raises(DocumentNotFoundError, match="matches no document format"):
        find_page_corners(white_rectangle_on_dark(width_px, height_px))


def test_id_card_shaped_outline_is_accepted():
    result = find_page_corners(white_rectangle_on_dark(round(300 * ID_CARD_RATIO), 300))
    assert document_shape_ratio(result.corners, (1000, 750)) == pytest.approx(ID_CARD_RATIO, abs=0.03)
