import cv2
import numpy as np
import pytest

from scanner.corners import (DocumentNotFoundError, edge_map, find_page_corners,
                             refine_corners, sides_look_like_page_edges)
from scanner.geometry import order_corners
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
