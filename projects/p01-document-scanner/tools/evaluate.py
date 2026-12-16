"""Quantitative evaluation on SYNTHETIC scenes with known ground truth.

    python -m tools.evaluate            # full run (about 10 minutes on 4 CPU cores)
    python -m tools.evaluate --quick    # small run for a smoke test

Seeds start at 1000. Seeds 0-9 were used while developing and tuning the
detector, so they are deliberately excluded: these numbers are measured
on scenes the parameters were never adjusted for.

Experiments:
  E1  corner detection per condition: catalog baseline (contour only)
      vs the full detector (contour + region + Hough fallback)
  E2  page aspect ratio: naive edge lengths vs perspective recovery
  E3  binarisation quality (text-pixel F1) with and without shadow flattening
  E4  OCR character error rate after each enhancement option (needs Tesseract)

Writes results/evaluation.md and results/evaluation.json.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scanner import DocumentNotFoundError, scan_document
from scanner.enhance import enhance
from scanner.geometry import A4_RATIO, naive_aspect_ratio, order_corners
from scanner.pdf import tesseract_available
from tools.synthetic import CONDITIONS, PAGE_H, PAGE_W, make_scene

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIRST_SEED = 1000
CORRECT_PX = 10.0  # a detection counts as correct if every corner is within 10 px (frame 1200x1600)


def long_short(ratio: float) -> float:
    return max(ratio, 1 / ratio)


def corner_error(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(order_corners(found) - order_corners(truth), axis=1).max())


def e1_e2_detection(n: int) -> tuple[dict, dict]:
    detection, ratios = {}, {"naive": [], "perspective": [], "focal_solved": 0, "focal_default": 0}
    for condition in CONDITIONS:
        detection[condition] = {}
        for strategy in ("contour", "auto"):
            stats = {"correct": 0, "wrong": 0, "refused": 0, "errors": [], "methods": {}, "seconds": []}
            for seed in range(FIRST_SEED, FIRST_SEED + n):
                scene = make_scene(condition, seed)
                start = time.perf_counter()
                try:
                    result = scan_document(scene["image"], strategy=strategy)
                except DocumentNotFoundError:
                    stats["seconds"].append(time.perf_counter() - start)
                    stats["correct" if scene["corners"] is None else "refused"] += 1
                    continue
                stats["seconds"].append(time.perf_counter() - start)
                stats["methods"][result.method] = stats["methods"].get(result.method, 0) + 1
                if scene["corners"] is None:
                    stats["wrong"] += 1
                    continue
                err = corner_error(result.corners, scene["corners"])
                if err > CORRECT_PX:
                    stats["wrong"] += 1
                    continue
                stats["correct"] += 1
                stats["errors"].append(err)
                if strategy == "auto":
                    ratios["naive"].append(abs(long_short(naive_aspect_ratio(result.corners)) - A4_RATIO) / A4_RATIO)
                    measured = result.geometry["measured_ratio"]
                    ratios["perspective"].append(abs(long_short(measured) - A4_RATIO) / A4_RATIO)
                    ratios["focal_" + result.geometry["focal_source"]] += 1
            detection[condition][strategy] = stats
            print(f"E1 {condition:16s} {strategy:7s} correct {stats['correct']}/{n} "
                  f"wrong {stats['wrong']} refused {stats['refused']}")
    return detection, ratios


def text_f1(binary: np.ndarray, ink: np.ndarray) -> float:
    """F1 of predicted ink pixels against the true ink mask, with a 1 px
    tolerance (anti-aliased letter borders are ambiguous by nature)."""
    predicted = binary == 0
    truth_wide = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    pred_wide = cv2.dilate(predicted.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    precision = (predicted & truth_wide).sum() / max(predicted.sum(), 1)
    recall = (ink & pred_wide).sum() / max(ink.sum(), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-9))


def warp_to_page(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    target = np.float32([[0, 0], [PAGE_W - 1, 0], [PAGE_W - 1, PAGE_H - 1], [0, PAGE_H - 1]])
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(image, homography, (PAGE_W, PAGE_H), flags=cv2.INTER_CUBIC)


def e3_binarization(n: int) -> dict:
    """Rectify with the TRUE corners so only the enhancement step is measured."""
    out = {}
    for condition in ("frontal", "shadow", "hard_shadow", "low_contrast"):
        scores = {"threshold only": [], "flatten + threshold": []}
        for seed in range(FIRST_SEED, FIRST_SEED + n):
            scene = make_scene(condition, seed, close_up=True)
            page = warp_to_page(scene["image"], scene["corners"])
            scores["threshold only"].append(text_f1(enhance(page, "bw", flatten=False), scene["ink"]))
            scores["flatten + threshold"].append(text_f1(enhance(page, "bw", flatten=True), scene["ink"]))
        out[condition] = scores
        print(f"E3 {condition}: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in scores.items()))
    return out


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def normalise_text(text: str) -> str:
    return " ".join(text.split())


def e4_ocr(n: int) -> dict | None:
    """OCR on full pipeline output (detected corners), close-up photos."""
    if not tesseract_available():
        print("E4 skipped: Tesseract not installed")
        return None
    import pytesseract
    variants = {"gray, no flattening": ("gray", False), "b/w, no flattening": ("bw", False),
                "gray, flattened": ("gray", True), "b/w, flattened": ("bw", True)}
    out = {}
    for condition in ("frontal", "shadow", "hard_shadow"):
        cer = {name: [] for name in variants}
        for seed in range(FIRST_SEED, FIRST_SEED + n):
            scene = make_scene(condition, seed, close_up=True)
            truth = normalise_text(" ".join(scene["text"]))
            for name, (mode, flatten) in variants.items():
                try:
                    result = scan_document(scene["image"], mode=mode, flatten=flatten)
                except DocumentNotFoundError:
                    cer[name].append(1.0)
                    continue
                text = normalise_text(pytesseract.image_to_string(result.scan, lang="eng", config="--psm 6"))
                cer[name].append(levenshtein(text, truth) / len(truth))
        out[condition] = cer
        print(f"E4 {condition}: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in cer.items()))
    return out


def write_report(detection, ratios, binar, ocr, n_detect, n_enh) -> None:
    RESULTS.mkdir(exist_ok=True)
    lines = ["# Evaluation on SYNTHETIC scenes", "",
             "Generated by `python -m tools.evaluate`. Scenes are synthetic (see `tools/synthetic.py`);",
             f"seeds {FIRST_SEED}+ were never used during tuning. Frame size 1200 x 1600 px.", "",
             f"## E1 — Corner detection ({n_detect} scenes per condition)", "",
             f"Correct = all four corners within {CORRECT_PX:.0f} px. For `no_document`, correct = refused.", "",
             "| Condition | Contour only (catalog baseline) | Full detector | Wrong (full) | Refused (full) "
             "| Mean corner error (full) | Methods used (full) |",
             "|---|---|---|---|---|---|---|"]
    for condition, by_strategy in detection.items():
        base, full = by_strategy["contour"], by_strategy["auto"]
        err = f"{np.mean(full['errors']):.2f} px" if full["errors"] else "–"
        methods = ", ".join(f"{k} {v}" for k, v in sorted(full["methods"].items())) or "–"
        lines.append(f"| {condition} | {base['correct']}/{n_detect} | {full['correct']}/{n_detect} | "
                     f"{full['wrong']} | {full['refused']} | {err} | {methods} |")
    total_base = sum(d["contour"]["correct"] for d in detection.values())
    total_full = sum(d["auto"]["correct"] for d in detection.values())
    total_wrong = sum(d["auto"]["wrong"] for d in detection.values())
    all_times = [t for d in detection.values() for t in d["auto"]["seconds"]]
    total = n_detect * len(detection)
    lines += ["", f"**Overall:** contour only {total_base}/{total}, full detector {total_full}/{total}, "
              f"wrong answers {total_wrong}. Median time per photo (full detector, this machine): "
              f"{np.median(all_times):.2f} s.", ""]

    naive, persp = np.array(ratios["naive"]) * 100, np.array(ratios["perspective"]) * 100
    lines += [f"## E2 — Page aspect ratio (A4 = 1.414), correctly detected pages ({len(naive)})", "",
              "| Method | Mean error | Max error |", "|---|---|---|",
              f"| Naive edge lengths | {naive.mean():.2f} % | {naive.max():.2f} % |",
              f"| Perspective recovery (Zhang & He) | {persp.mean():.2f} % | {persp.max():.2f} % |",
              "", f"Focal length solved from the corners in {ratios['focal_solved']} pages; "
              f"phone-lens default used in {ratios['focal_default']}.", ""]

    lines += [f"## E3 — Binarisation quality, text-pixel F1 ({n_enh} close-up scenes per condition)", "",
              "Pages rectified with the true corners, so only the enhancement step is measured.", "",
              "| Condition | Threshold only | Flatten + threshold |", "|---|---|---|"]
    for condition, scores in binar.items():
        lines.append(f"| {condition} | {np.mean(scores['threshold only']):.3f} | "
                     f"{np.mean(scores['flatten + threshold']):.3f} |")
    lines.append("")

    if ocr is None:
        lines += ["## E4 — OCR", "", "Not run: Tesseract was not installed.", ""]
    else:
        names = list(next(iter(ocr.values())).keys())
        lines += [f"## E4 — OCR character error rate ({n_enh} close-up scenes per condition, Tesseract, lower is better)", "",
                  "Full pipeline including corner detection.", "",
                  "| Condition | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for condition, cer in ocr.items():
            lines.append(f"| {condition} | " + " | ".join(f"{np.mean(cer[k]) * 100:.1f} %" for k in names) + " |")
        lines.append("")

    (RESULTS / "evaluation.md").write_text("\n".join(lines))
    raw = {"detection": {c: {s: {k: v for k, v in st.items() if k != "seconds"} for s, st in d.items()}
                         for c, d in detection.items()},
           "aspect_ratio_errors": ratios, "binarization_f1": binar, "ocr_cer": ocr}
    (RESULTS / "evaluation.json").write_text(json.dumps(raw, indent=1, default=float))
    print("wrote", RESULTS / "evaluation.md")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="few scenes, for a smoke test")
    args = parser.parse_args()
    n_detect, n_enh = (3, 2) if args.quick else (20, 8)
    detection, ratios = e1_e2_detection(n_detect)
    binar = e3_binarization(n_enh)
    ocr = e4_ocr(n_enh)
    write_report(detection, ratios, binar, ocr, n_detect, n_enh)


if __name__ == "__main__":
    main()
