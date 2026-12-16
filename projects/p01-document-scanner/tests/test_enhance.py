import numpy as np
import pytest

from scanner.enhance import binarize, enhance, flatten_illumination


def shaded_page():
    """Gray page with dark text strokes under a strong left-to-right shadow."""
    page = np.full((400, 300), 230.0)
    page[50:350:20, 40:260] = 40           # 'text' lines, 1 px tall
    shading = np.linspace(0.35, 1.0, 300)[None, :]
    return (page * shading).astype(np.uint8)


def test_flattening_makes_paper_uniform():
    page = shaded_page()
    paper_rows = np.r_[0:45, 355:400]
    before = page[paper_rows].std()
    after = flatten_illumination(page)[paper_rows].std()
    assert after < 0.25 * before


def test_flattening_keeps_text_dark():
    flat = flatten_illumination(shaded_page())
    assert flat[50, 50] < 80 and flat[50, 250] < 80     # text in shadow and in light
    assert flat[10, 50] > 200 and flat[10, 250] > 200   # paper in shadow and in light


def test_binarize_outputs_only_black_and_white():
    out = binarize(shaded_page())
    assert set(np.unique(out)) <= {0, 255}


@pytest.mark.parametrize("mode,ndim", [("bw", 2), ("gray", 2), ("color", 3)])
def test_enhance_modes(mode, ndim):
    color = np.dstack([shaded_page()] * 3)
    assert enhance(color, mode).ndim == ndim


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        enhance(np.zeros((10, 10, 3), np.uint8), "sepia")
