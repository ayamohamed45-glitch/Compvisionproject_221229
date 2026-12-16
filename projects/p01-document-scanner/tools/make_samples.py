"""Write a small set of SYNTHETIC sample photos (one per condition) to
data/synthetic/, each with a JSON file holding its ground-truth corners.

    python -m tools.make_samples
"""

import json
from pathlib import Path

import cv2

from tools.synthetic import CONDITIONS, make_scene

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic"
SAMPLE_SEED = 500  # outside both the tuning seeds (0-9) and the evaluation seeds (1000+)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        scene = make_scene(condition, SAMPLE_SEED)
        stem = f"synthetic_{condition}"
        cv2.imwrite(str(OUT_DIR / f"{stem}.jpg"), scene["image"], [cv2.IMWRITE_JPEG_QUALITY, 88])
        truth = {
            "synthetic": True,
            "condition": condition,
            "seed": SAMPLE_SEED,
            "corners_tl_tr_br_bl": None if scene["corners"] is None else scene["corners"].round(2).tolist(),
            "focal_px": scene["focal_px"],
            "page_mm": [210, 297],
        }
        (OUT_DIR / f"{stem}.json").write_text(json.dumps(truth, indent=2))
        print("wrote", stem)


if __name__ == "__main__":
    main()
