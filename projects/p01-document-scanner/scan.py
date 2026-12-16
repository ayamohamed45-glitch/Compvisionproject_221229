"""Command-line document scanner.

Examples:
    python scan.py photo.jpg
    python scan.py photos/ --mode gray --paper a4 --pdf notes.pdf
    python scan.py photos/ --pdf notes.pdf --ocr eng+ara
    python scan.py card.jpg --paper id-card --mode color
    python scan.py page.jpg --corners "102,80 890,95 910,1240 80,1220"
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from scanner import DocumentNotFoundError, load_image, scan_document
from scanner.pdf import save_pdf
from scanner.visualize import draw_corners, stage_strip

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_inputs(paths: list[str]) -> list[Path]:
    files = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        else:
            files.append(path)
    return files


def parse_corners(text: str) -> np.ndarray:
    try:
        points = [tuple(float(v) for v in pair.split(",")) for pair in text.split()]
        corners = np.array(points, dtype=np.float64)
    except ValueError:
        corners = np.zeros((0, 2))
    if corners.shape != (4, 2):
        raise argparse.ArgumentTypeError('expected 4 points like "x1,y1 x2,y2 x3,y3 x4,y4"')
    return corners


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Rectify and clean up photos of documents.")
    parser.add_argument("inputs", nargs="+", help="image files and/or folders")
    parser.add_argument("--out-dir", default="output", help="where scans are written (default: output/)")
    parser.add_argument("--mode", choices=["bw", "gray", "color"], default="bw")
    parser.add_argument("--paper", choices=["auto", "a4", "id-card"], default="auto",
                        help="auto: aspect ratio from perspective; otherwise force the known ratio")
    parser.add_argument("--focal-px", type=float, default=None,
                        help="camera focal length in px at this photo size (e.g. from calibration)")
    parser.add_argument("--corners", type=parse_corners, default=None,
                        help="manual corners for a single image, any order")
    parser.add_argument("--no-flatten", action="store_true", help="skip shadow flattening")
    parser.add_argument("--save-stages", action="store_true",
                        help="also save a figure of the intermediate stages for each photo")
    parser.add_argument("--pdf", default=None, help="also write all scans into this PDF")
    parser.add_argument("--ocr", default=None, metavar="LANG",
                        help='make the PDF searchable with Tesseract, e.g. "eng", "ara", "eng+ara"')
    args = parser.parse_args(argv)

    files = collect_inputs(args.inputs)
    if not files:
        parser.error("no images found in the given inputs")
    if args.corners is not None and len(files) != 1:
        parser.error("--corners only makes sense with a single image")
    if args.ocr and not args.pdf:
        parser.error("--ocr needs --pdf")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages, failures = [], 0
    for path in files:
        try:
            image = load_image(path)
            result = scan_document(image, mode=args.mode, paper=args.paper,
                                   corners=args.corners, focal_px=args.focal_px,
                                   flatten=not args.no_flatten)
        except (DocumentNotFoundError, FileNotFoundError, ValueError) as error:
            print(f"[skip] {path.name}: {error}")
            failures += 1
            continue

        out_path = out_dir / f"{path.stem}_scan.png"
        cv2.imwrite(str(out_path), result.scan)
        pages.append(result.scan)
        geo = result.geometry
        ratio = max(geo["measured_ratio"], 1 / geo["measured_ratio"])
        print(f"[ok]   {path.name}: corners by {result.method} (confidence {result.confidence:.2f}), "
              f"page ratio {ratio:.3f} (A4 = 1.414), focal {geo['focal_px']:.0f}px "
              f"({geo['focal_source']}), output {geo['size'][0]}x{geo['size'][1]} -> {out_path}")
        if args.save_stages:
            cv2.imwrite(str(out_dir / f"{path.stem}_corners.jpg"), draw_corners(image, result))
            cv2.imwrite(str(out_dir / f"{path.stem}_stages.jpg"), stage_strip(image, result))

    if args.pdf and pages:
        try:
            pdf_path = save_pdf(pages, args.pdf, ocr_lang=args.ocr)
            print(f"PDF with {len(pages)} page(s): {pdf_path}")
        except RuntimeError as error:
            print(f"[error] {error}")
            return 2
    print(f"done: {len(pages)} scanned, {failures} skipped")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
