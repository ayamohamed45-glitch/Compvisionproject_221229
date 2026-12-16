import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import scan
from scanner import load_image, scan_document
from scanner.geometry import A4_RATIO
from scanner.pdf import save_pdf, tesseract_available

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def test_load_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")
    fake = tmp_path / "notes.jpg"
    fake.write_text("this is not an image")
    with pytest.raises(ValueError):
        load_image(fake)


def test_manual_corners_any_order():
    image = np.full((500, 400, 3), 30, np.uint8)
    corners = np.array([[50, 40], [350, 60], [330, 460], [70, 440]], float)
    cv2.fillPoly(image, [corners.astype(np.int32)], (235, 235, 235))
    result = scan_document(image, corners=corners[[2, 0, 3, 1]], mode="gray")
    assert result.method == "manual"
    assert result.scan.mean() > 200  # only paper inside


def test_grayscale_and_alpha_inputs_are_accepted():
    image = cv2.imread(str(SAMPLES / "synthetic_frontal.jpg"))
    assert scan_document(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)).scan.size
    assert scan_document(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)).scan.size


def test_paper_a4_forces_ratio():
    image = cv2.imread(str(SAMPLES / "synthetic_tilted.jpg"))
    result = scan_document(image, paper="a4")
    w, h = result.geometry["size"]
    assert max(w, h) / min(w, h) == pytest.approx(A4_RATIO, rel=0.01)


def test_samples_have_ground_truth_files():
    for image_path in SAMPLES.glob("*.jpg"):
        truth = json.loads(image_path.with_suffix(".json").read_text())
        assert truth["synthetic"] is True


def test_pdf_without_ocr(tmp_path):
    from pypdf import PdfReader
    pages = [np.full((300, 200), 255, np.uint8), np.full((300, 200, 3), 200, np.uint8)]
    path = save_pdf(pages, tmp_path / "out.pdf")
    assert len(PdfReader(path).pages) == 2


@pytest.mark.skipif(not tesseract_available(), reason="Tesseract not installed")
def test_searchable_pdf_contains_text(tmp_path):
    from pypdf import PdfReader
    page = np.full((400, 1200), 255, np.uint8)
    cv2.putText(page, "HOMOGRAPHY", (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 4, 0, 10)
    path = save_pdf([page], tmp_path / "ocr.pdf", ocr_lang="eng")
    assert "HOMOGRAPHY" in PdfReader(path).pages[0].extract_text().upper()


def test_cli_scans_folder_and_reports_skips(tmp_path, capsys):
    code = scan.main([str(SAMPLES), "--out-dir", str(tmp_path), "--pdf", str(tmp_path / "all.pdf")])
    out = capsys.readouterr().out
    assert code == 1                                   # the no-document sample is skipped
    assert "[skip] synthetic_no_document.jpg" in out
    assert (tmp_path / "synthetic_frontal_scan.png").exists()
    assert (tmp_path / "all.pdf").exists()


def test_cli_rejects_bad_corner_string():
    with pytest.raises(SystemExit):
        scan.main(["x.jpg", "--corners", "1,2 3,4"])
