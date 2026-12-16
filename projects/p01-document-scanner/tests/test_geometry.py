import cv2
import numpy as np
import pytest

from scanner.geometry import (A4_RATIO, estimate_aspect_ratio, homography_from_points,
                              naive_aspect_ratio, order_corners, quad_angles_deg, snap_ratio)

W, H, F = 1200, 1600, 1150.0


def project_a4(rx, ry, rz, distance=600.0):
    """Image corners (TL, TR, BR, BL) of a portrait A4 sheet seen by a known camera."""
    w, h = 210.0, 297.0
    obj = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    pts, _ = cv2.projectPoints(obj, np.radians([rx, ry, rz]), np.array([0.0, 0.0, distance]), k, None)
    return pts.reshape(4, 2)


@pytest.mark.parametrize("angle", [0, 10, 44, 45, 46, 80, -30])
def test_order_corners_any_rotation_and_input_order(angle):
    square = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], float)
    center = square.mean(axis=0)
    rot = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
    rotated = np.column_stack([square, np.ones(4)]) @ rot.T
    shuffled = rotated[[2, 0, 3, 1]]
    ordered = order_corners(shuffled)
    # Clockwise (in image coordinates) and the first corner has the smallest x + y.
    assert np.argmin(ordered.sum(axis=1)) == 0
    edge1, edge2 = ordered[1] - ordered[0], ordered[2] - ordered[1]
    assert edge1[0] * edge2[1] - edge1[1] * edge2[0] > 0
    assert sorted(map(tuple, ordered.round(6))) == sorted(map(tuple, rotated.round(6)))


def test_dlt_homography_matches_opencv():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 1000, (4, 2))
    dst = src + rng.uniform(-150, 150, (4, 2))
    ours = homography_from_points(src, dst)
    reference = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    np.testing.assert_allclose(ours, reference / reference[2, 2], rtol=1e-4, atol=1e-6)


def test_dlt_needs_four_pairs():
    with pytest.raises(ValueError):
        homography_from_points(np.zeros((3, 2)), np.zeros((3, 2)))


@pytest.mark.parametrize("pose", [(30, 25, 10), (-40, 15, -30), (25, -35, 5)])
def test_aspect_ratio_with_solved_focal(pose):
    corners = order_corners(project_a4(*pose))
    ratio, focal, source = estimate_aspect_ratio(corners, (W, H))
    assert source == "solved"
    assert focal == pytest.approx(F, rel=0.01)
    assert max(ratio, 1 / ratio) == pytest.approx(A4_RATIO, rel=0.005)


@pytest.mark.parametrize("pose", [(35, 0, 0), (0, 30, 0), (0, 0, 5)])
def test_aspect_ratio_single_axis_tilt_uses_given_focal(pose):
    # Tilted about one axis only: f cannot be solved, but with f known the ratio is exact.
    corners = order_corners(project_a4(*pose))
    ratio, _, source = estimate_aspect_ratio(corners, (W, H), focal_px=F)
    assert source == "given"
    assert max(ratio, 1 / ratio) == pytest.approx(A4_RATIO, rel=0.002)


def test_perspective_recovery_beats_naive_ratio_under_tilt():
    corners = order_corners(project_a4(40, 15, -10))
    ratio, _, _ = estimate_aspect_ratio(corners, (W, H))
    naive = naive_aspect_ratio(corners)
    assert abs(max(ratio, 1 / ratio) - A4_RATIO) < 0.01
    assert abs(max(naive, 1 / naive) - A4_RATIO) > 0.1


def test_snap_ratio_keeps_orientation():
    assert snap_ratio(0.69, "a4") == pytest.approx(1 / A4_RATIO)
    assert snap_ratio(1.5, "a4") == pytest.approx(A4_RATIO)


def test_quad_angles_of_rectangle():
    rect = np.array([[0, 0], [4, 0], [4, 2], [0, 2]], float)
    np.testing.assert_allclose(quad_angles_deg(rect), [90, 90, 90, 90])
