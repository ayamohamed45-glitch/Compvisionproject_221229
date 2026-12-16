# P01 — Automatic Document & ID Scanner

Turns a phone photo of a page or card, taken at an angle, into a flat, correctly proportioned, clean scan, and can batch a folder of photos into a (searchable) PDF.

**Key result (synthetic test scenes, held-out seeds):** 191/200 photos handled correctly (pages found within 10 px, or correctly refused) vs 143/200 for the catalog's contour-only baseline, with 3 confident wrong answers; page proportions recovered within 0.38 % on average vs 7.46 % for the naive method.
**On the first 37 real photos it does much worse:** 4/9 cards found correctly (none wrong), but 0/28 photos of a stapled page lying on a stack of sheets (2 wrong, 26 refused). See §11.

> **Status: `Tested` · `Awaiting real-world data`.** §11 E1–E4 were measured on **synthetic** scenes with known ground truth (generated, not photographed, and labelled as such). A first batch of 37 real phone photos has been run (§11, "Real photos"); because it was used to find and fix problems, it is development data, not an independent test. A second, held-out batch is still needed; the capture list is in `docs/planning/data_capture_checklist.md` (P01).

![pipeline stages](results/pipeline_stages.jpg)

---

## 1. Overview

Given a photo, the scanner:

1. finds the four page corners automatically, using three complementary detectors that are scored on the same terms and can refuse to answer;
2. recovers the page's **true** width/height ratio from perspective (so a tilted A4 sheet comes out as A4, not stretched);
3. warps the page flat with a homography computed by our own DLT implementation;
4. removes shadows and uneven lighting, then thresholds the page to a clean black-and-white scan (or keeps gray or colour);
5. optionally writes all pages to one PDF with an invisible OCR text layer (Tesseract; English and Arabic).

## 2. Real-world problem

Students photograph lecture notes, forms and ID cards with phones all the time. The photos are skewed, shadowed by the phone or a hand, and taken on whatever desk is nearby. That makes them hard to read, hard to print and impossible to search. A department that wants to digitise printed (including Arabic) teaching material faces the same problem at scale. The catalog calls this "the CamScanner problem".

## 3. Objectives

- Implement the catalog pipeline: Canny → contour/corner detection → homography → `warpPerspective` → adaptive threshold.
- Stretch goal 1: find corners **without user clicks**, including when the outline is broken, using Hough-line intersections of the page edges.
- Stretch goal 2: batch-process a folder into a **searchable PDF**.
- Measure the result: corner accuracy, page proportions, binarisation quality and OCR error, instead of only showing pictures.
- Never return a confidently wrong page: refuse and explain instead.

## 4. Algorithms and computer-vision concepts

| Stage | Technique | Course link |
|---|---|---|
| Edge map | Grayscale, morphological closing to erase text, Gaussian blur, Canny with thresholds taken from the image's own gradient distribution | Lab 2 (filtering), Lab 4 (Canny) |
| Corners, strategy 1 | `findContours` → convex hull → `approxPolyDP` to a quadrilateral | Lab 4 |
| Corners, strategy 2 | Largest edge-free region (the page interior), simplified the same way | Morphology |
| Corners, strategy 3 | Standard Hough transform, lines split into two direction families with k-means on the doubled angle, every 2 × 2 line combination intersected and scored | Lab 4 (Hough) |
| Candidate scoring | Edge support along the outline + a physical page-edge test (consistent contrast and sharpness across each side) | — |
| Corner refinement | Each side re-fitted to nearby edge pixels (`fitLine`, Huber loss), sides re-intersected | — |
| Page proportions | Focal length and true aspect ratio from the four corners (Zhang & He 2007), or from a known focal length | Lab 7–8 (camera matrix K) |
| Rectification | Homography by normalised DLT (own implementation, checked against OpenCV), `warpPerspective` | Lab 7 |
| Enhancement | Illumination flattening (closing + median background, division), Gaussian adaptive threshold | Lab 2 |
| Searchable PDF | Tesseract OCR text layer, merged with `pypdf` | — |

## 5. Methodology

### 5.1 Finding the page

Detection runs on a copy resized to 1000 px on the long side; the corners are scaled back at the end.

**Edge map.** Text inside the page produces thousands of edges that compete with the page outline, so a morphological closing with a 9 × 9 kernel first paints the thin dark strokes over with the paper colour. Canny thresholds are then taken from the 99th percentile of the Sobel gradient magnitude (`high = 0.3 × p99`, `low = 0.4 × high`). This replaced the common "median intensity ± 33 %" rule after it failed on a white page on a pale desk: that rule scales thresholds with *brightness*, but Canny compares *gradients*, so on bright scenes it pushed the high threshold to 255 and the page outline disappeared.

**Three candidate sources.**

1. *Contour* (the catalog method): contours of the edge map, convex hull, `approxPolyDP` with tolerances of 1–5 % of the perimeter until exactly four vertices remain.
2. *Edge-free region*: on a strongly textured desk (wood grain, a patterned cloth) the page outline merges with background edges, so no closed page contour exists. The page is still the one large area **without** edges inside it, so the largest such region is simplified the same way.
3. *Hough lines*: when a corner is outside the frame or under a finger, no closed shape exists at all. The page's straight sides still produce strong Hough lines. The strongest lines (explicitly sorted by votes: plain `cv2.HoughLines` did not return them in vote order) are split into two direction families with k-means on (cos 2θ, sin 2θ), so that lines at 1° and 179° fall in the same family. Every pair-of-pairs is intersected, and corners up to 25 % outside the frame are allowed.

**Scoring and refusing.** Every candidate quadrilateral must be convex, cover at least 5 % of the frame, and have interior angles between 35° and 145°. It is then scored by **edge support**: the fraction of its visible outline that lies on edge pixels, with each visible side required to be at least half supported. Edge support alone was fooled by textured desks, where almost any line lies on *some* edges, and by shadow boundaries. So each side must also pass a **page-edge test**, sampled at 40 points along the side:

- *consistent contrast*: the intensity 7 px inside differs from 7 px outside, with the same sign along the side (paper brighter than desk, or darker), judged in 6 segments of which at least 4 must pass. Texture flips the sign; a line that runs along the page and then continues across the desk fails on the desk segments; a finger over one corner spoils at most two segments.
- *sharpness*: the difference measured at ±2 px is at least 45 % of the one at ±7 px. Paper ends in a step; a shadow boundary is a soft ramp.

**Document shape.** Each remaining candidate must also have the shape of a document once perspective is removed: its long/short side ratio, recovered as in §5.2, must lie between 1.2 and 1.8. That range covers US Letter (1.29), A4 (1.41), ID-1 cards (1.59) and US Legal (1.65) with a margin for measurement error; it was set from these formats, not tuned on test data. This check was added after the first real photos: a page lying on a stack of sheets gave confident outlines with ratios of 1.13 (sheet plus part of the stack) and 25–47 (a thin strip between two parallel edges).

The best candidate must reach an edge support of 0.75, otherwise the scanner **refuses** with an explanation and suggests `--corners`.

**Refinement.** `approxPolyDP` keeps pixel-quantised contour vertices. Each side is therefore re-fitted to all edge pixels within 8 px of it (excluding the 10 % near each corner) with a Huber-robust `fitLine`, and the four lines are re-intersected. Sides with too little evidence (hidden under a finger) are kept as they were.

### 5.2 Getting the proportions right

The usual tutorial sets the output size from the longest top/bottom and left/right edges in the photo. Under perspective that is wrong: a page tilted away from the camera looks shorter than it is. We use the result of Zhang & He (*Whiteboard scanning and image enhancement*, Digital Signal Processing, 2007): with square pixels and the principal point at the image centre, the four corners determine both the focal length and the true aspect ratio. The two vanishing directions of the page are back-projected through K⁻¹, and their length ratio is the width/height ratio.

When the page is tilted about only one axis (very common), one vanishing point is at infinity and the focal length cannot be solved. We then use a phone-camera default (26 mm-equivalent lens, f ≈ 0.72 × the long image side), or `--focal-px` from a calibration such as Lab 8. `--paper a4` or `--paper id-card` force the known ratio instead.

![aspect ratio vs tilt](results/aspect_ratio_vs_tilt.png)

### 5.3 Rectification

The homography from the four corners to the output rectangle is computed with our own **normalised DLT** (Hartley normalisation, SVD), checked in the tests against `cv2.getPerspectiveTransform` (agreement within 1e-4 relative). The output height is the longer of the two vertical page edges in the photo, so the scan keeps the resolution the photo actually had. A margin of 0.8 % is trimmed so that a corner one or two pixels outside the paper does not leave a dark strip of desk.

### 5.4 Enhancement

- **Illumination flattening:** estimate the bare-paper brightness everywhere with a morphological closing (kernel ≈ 1/150 of the page, larger than a stroke) followed by a large median (≈ 1/25 of the page), then divide the page by it. Paper becomes uniformly white; ink keeps its relative darkness.
- **Adaptive threshold** (Gaussian, block ≈ 1/30 of the page, offset 15) for the black-and-white mode.

Two design changes came from looking at results rather than from the plan:

1. We first estimated the background with a plain dilation. On a **hard-edged** shadow that shifts the bright side of the shadow edge a few pixels into the shadow, and the threshold then draws the shadow edge as a black line. Closing (dilate, then erode) puts the edge back. On the tuning scenes this raised hard-shadow text F1 from 0.957 to 0.980, with no change on the other conditions.
2. The plan assumed flattening mainly helps the black-and-white output. Measurements say otherwise: on **soft** shadows adaptive thresholding already copes, and flattening matters most for the gray and colour outputs and for hard shadows (§12).

![enhancement modes](results/enhancement_modes.jpg)

## 6. Technologies

Python 3.13 · OpenCV 4.14 (contrib, for `ximgproc.thinning`) · NumPy · Pillow · Matplotlib (figures) · pypdf · Tesseract 5 via pytesseract (optional) · pytest.

## 7. Dataset

- **Synthetic scenes** (`tools/synthetic.py`): an A4 page with generated text is placed in 3D in front of a pinhole camera (f = 1150 px, 1200 × 1600 frame) and rendered over a generated background (dark desk, wood-like grain, checked cloth, cluttered shapes, pale desk), then degraded with uneven lighting, soft or hard shadows, a colour cast, blur, noise and JPEG compression. There are ten conditions, including a page with one corner outside the frame, a skin-coloured blob over a corner, and a frame with no page at all. The true corners, focal length, ink mask and text are known exactly.
- **Committed samples:** one synthetic photo per condition in `data/synthetic/` with ground-truth JSON.
- **Real photos, batch 1** (37 phone photos, 1600 × 1200 after WhatsApp compression, taken by the author on 2026-12-16): photos 1–9 show a decorated ID-1-size card on white paper; photos 10–37 show the cover page of a stapled, folded A4 exam paper lying on the rest of the stack, on a patterned bedsheet, with fingers or hand shadows in some shots. The photos are not committed (`data/raw/`, gitignored); `data/real_photos_batch1.csv` lists them by original file name, with notes and the review verdicts.
- **Printables:** `data/printables/mock_id_cards_A4.pdf`, specimen ID cards with invented data, printed at true ID-1 size, for photographing instead of real IDs.

## 8. Installation

```bash
cd projects/p01-document-scanner
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional, for searchable PDFs (Ubuntu/Debian; on Windows use the UB-Mannheim installer):
sudo apt install tesseract-ocr tesseract-ocr-ara
```

Verified from a fresh virtual environment with Python 3.13 on Linux: install, `pytest` and the CLI (46 tests at the time; 50 now, run in the same environment).

## 9. Execution

```bash
python scan.py data/synthetic/synthetic_shadow.jpg --save-stages      # one photo, plus a stages figure
python scan.py data/synthetic --pdf output/all.pdf                    # a folder into one PDF
python scan.py photos/ --pdf notes.pdf --ocr eng+ara                  # searchable PDF (needs Tesseract)
python scan.py card.jpg --paper id-card --mode color                  # ID card, colour output
python scan.py page.jpg --corners "102,80 890,95 910,1240 80,1220"    # manual corners, any order
python -m pytest                                                      # tests
python -m tools.evaluate                                              # regenerate results/evaluation.md
python -m tools.evaluate_real                                         # real photos in data/raw/batch1 -> results/real_photos_batch1.md
python -m tools.make_figures                                          # regenerate the README figures
```

Each photo prints the method used, the confidence, the recovered page ratio and the focal length source. Photos where no page can be found are skipped with a reason (exit code 1 if any were skipped).

## 10. Screenshots and outputs

All images below are **synthetic** scenes.

![hard cases](results/hard_cases.jpg)

Outline colours: green = contour, blue = edge-free region, orange = Hough, purple = manual corners.

## 11. Experimental results

From `results/evaluation.md` (generated by `python -m tools.evaluate`). The scenes use **seeds 1000+**; seeds 0–9 were used while developing and tuning, so these scenes were not used to choose any parameter. *(Two disclosures. (1) While deciding between dilation and closing for the background estimate, I first ran a comparison on four evaluation seeds (1000–1003) by mistake. The decision was then re-made on the tuning seeds 0–9, where it gave the same answer. (2) The table below is the second run on these seeds: the first run showed the hard-shadow failure, and the document-shape check was added afterwards. The check was motivated by real photos and its range comes from paper formats, and it was checked on tuning seeds 0–19 before this re-run, but hard shadows are no longer a condition I had never seen fail.)*

### E1 — Corner detection (20 scenes per condition)

| Condition | Contour only (catalog baseline) | Full detector | Wrong (full) | Refused (full) | Mean corner error (full) | Methods used (full) |
|---|---|---|---|---|---|---|
| frontal | 20/20 | 20/20 | 0 | 0 | 0.86 px | contour 20 |
| tilted | 20/20 | 20/20 | 0 | 0 | 0.85 px | contour 20 |
| steep | 20/20 | 20/20 | 0 | 0 | 1.00 px | contour 20 |
| shadow (soft) | 16/20 | 18/20 | 2 | 0 | 2.95 px | contour 18, hough 2 |
| hard_shadow | 7/20 | **14/20** | **1** | 5 | 1.14 px | contour 8, hough 7 |
| busy_background | 20/20 | 20/20 | 0 | 0 | 1.28 px | contour 20 |
| low_contrast | 20/20 | 20/20 | 0 | 0 | 2.02 px | contour 20 |
| cut_corner | 0/20 | 20/20 | 0 | 0 | 0.89 px | hough 20 |
| finger | 0/20 | 19/20 | 0 | 1 | 1.13 px | hough 19 |
| no_document (refusing is correct) | 20/20 | 20/20 | 0 | 0 | – | – |
| **Total** | **143/200** | **191/200** | **3** | **6** | | |

Median time per photo with the full detector: 0.06 s on this machine (4 CPU cores). Photos that need the Hough stage take longer.

**Reading the table.**
- The Hough fallback is what makes the cut-off-corner and finger cases work at all (0/20 → 20/20 and 19/20).
- **Hard-edged shadows are the main weakness.** Before the document-shape check, 6 of 20 were wrong, each time the *shadow itself* taken as the page: a large, sharp, convex dark polygon passes the edge tests, because nothing in the detector requires a page to be lighter than its surroundings. The shape check turns 5 of these into refusals (the shadow polygons are not document-shaped), but does not find the page: the correct count stays at 14/20. One wrong answer remains. A dark object that happens to have a document's shape (a tablet, a book) can still be mistaken for the page.
- The 2 "wrong" soft-shadow cases are near misses (largest corner error 11 and 12 px against the 10 px limit), not gross errors.

### Real photos, batch 1 (development data)

From `results/real_photos_batch1.md` (generated by `python -m tools.evaluate_real`). Real photos have no exact ground-truth corners, so every accepted outline was judged **by eye** on the overlay and the scan, and the verdict is stored in `data/real_photos_batch1.csv`. If a code change alters an outline, the script reports "needs re-review" instead of reusing the verdict.

| Subject | Photos | Correct | Wrong | Refused |
|---|---|---|---|---|
| Card (ID-1 size) on white paper | 9 | 4 | 0 | 5 |
| Stapled A4 page on a stack of sheets | 28 | 0 | 2 | 26 |

Before the document-shape check the page photos gave **9** wrong answers (19 refusals); the check turned 7 of them into refusals. The 4 cards that were found come out with a long/short ratio of 1.553–1.577; the ID-1 standard is 1.586, so the error is 0.6–2.1 % (assuming the card is ID-1 size; it was not measured).

**Why the page photos fail** (found by looking at the edge maps and intensity profiles):
- **Paper on paper.** The page lies on identical white sheets. Where the top sheet meets the one below, there is only a faint gray line, too weak for Canny at thresholds that suit the rest of the photo. The synthetic scenes never put paper on paper.
- **The page fills the frame.** In many shots a page corner or a whole side is outside the photo or touches its border, so no closed outline exists and the Hough stage lacks a fourth side.
- **The page is folded** (a crease across it), so even a correct outline would not give a flat scan; a homography models a plane.

**Why 5 cards were refused.** The card's artwork has white lettering running along one long side, on white paper. Along that stretch the only visible boundary is the card's thin dark rim, and the text-removal closing in the edge map erases thin dark features. The side then fails the consistent-contrast test (3 of 6 segments without contrast, at most 2 allowed). I also found that the sharpness test is centred on the outline while the real step on these cards sits 3–5 px outside it; searching for the step within ±5 px fixed three of the four sides, but changed no result on its own, so it was not kept.

### E2 — Page proportions (171 correctly detected pages)

| Method | Mean error vs A4 | Max error |
|---|---|---|
| Naive edge lengths (tutorial method) | 7.46 % | 28.58 % |
| Perspective recovery (Zhang & He) | **0.38 %** | 3.51 % |

The focal length was solved from the corners for 139 pages; the phone-lens default was used for 32 (single-axis tilt).

### E3 — Binarisation, text-pixel F1 (8 close-up scenes per condition, true corners)

| Condition | Adaptive threshold only | Flatten + threshold |
|---|---|---|
| frontal | 0.983 | 0.982 |
| shadow (soft) | 0.978 | 0.977 |
| hard_shadow | 0.969 | **0.976** |
| low_contrast | 0.987 | 0.985 |

### E4 — OCR character error rate (8 close-up scenes per condition, Tesseract `eng`, full pipeline)

| Condition | Gray, no flattening | B/W, no flattening | Gray, flattened | B/W, flattened |
|---|---|---|---|---|
| frontal | 2.1 % | 3.2 % | 2.1 % | 3.0 % |
| shadow (soft) | 60.7 % | 2.8 % | **2.3 %** | 2.9 % |
| hard_shadow | 62.9 % | 13.9 % | **12.3 %** | 14.2 % |

**What E3 and E4 say about flattening.** It is essential for the gray output (OCR error 61 % → 2 % under a soft shadow) and helps binarisation under hard shadows. For black-and-white output under soft shadows it makes no measurable difference, because adaptive thresholding already compares each pixel with its own neighbourhood. Under hard shadows, OCR error stays around 12–14 % with every option: part of the page sits in deep shadow at low contrast, and the remaining errors are concentrated there.

## 12. Evaluation metrics

- **Corner detection:** a page counts as correctly found when all four corners are within 10 px of the truth (frame 1200 × 1600). For the no-page condition, refusing is the correct answer. *Wrong* (a confident but incorrect page) is reported separately from *refused*, because they have very different costs for a user.
- **Corner error:** the largest of the four corner distances, in pixels.
- **Real photos:** each photo is *correct*, *wrong* or *refused*. Accepted outlines are judged by eye (does the outline follow the physical edges of the document?), because no exact ground truth exists; the verdict is tied to the page ratio the scanner reported, so a changed outline must be judged again.
- **Aspect-ratio error:** |recovered long/short ratio − 1.4142| / 1.4142.
- **Text-pixel F1:** precision and recall of black pixels against the true ink mask, with 1 px tolerance for anti-aliased letter borders.
- **OCR character error rate (CER):** Levenshtein distance between Tesseract's output (`--psm 6`) and the true text, divided by the text length. Whitespace is normalised.

## 13. Limitations

- **Real-photo performance is poor on hard scenes and not yet measured on independent photos.** On batch 1 (§11) the scanner found 0 of 28 pages lying on a stack of white sheets and 4 of 9 cards. Synthetic scenes do not reproduce paper on paper, folded pages, glare or real textures, so the synthetic numbers overstate real-world accuracy.
- **A page on top of other paper** is usually not found: the boundary between two white sheets is too faint. A page photographed on a desk with the whole outline in view is the supported case.
- **The page must contrast with the background** along most of every side. A white page on a white table has no detectable outline; the scanner then refuses and needs `--corners`.
- **Flat pages only.** A homography models a plane; a page bulging near a book's spine stays curved.
- **Focal-length recovery assumes an uncropped photo** with the principal point near the centre. For cropped screenshots or digitally zoomed photos the default focal length or `--paper a4` should be used.
- **Large dark or bright quadrilaterals can be mistaken for the page** if they are document-shaped (E1, hard shadows: 1/20 still wrong, 5 refused). The detector accepts a page that is darker than its background, which also lets a sharp shadow or a dark object through.
- **Only document-shaped outlines are accepted** (long/short ratio 1.2–1.8). Square notes and long receipts are refused and need `--corners` (manual corners skip this check).
- **Speed:** the median is 0.06 s per photo, but photos that need the Hough fallback (which tries every 2 × 2 combination of up to 24 lines) take noticeably longer. Fine for batches; not designed for live video.
- **Resolution:** OCR quality depends on letter size in the photo. When a page fills only a small part of the frame, letters can be too small for Tesseract regardless of the enhancement; this is why the OCR experiment uses close-up photos.

## 14. Possible improvements

- **Pages on a stack of sheets:** detect the faint sheet-on-sheet boundary with locally adaptive edge thresholds, or accept the outline of the whole stack when the sheets are aligned. Either must be measured on a held-out batch of real photos.
- **Fix the remaining hard-shadow failure:** prefer candidates whose interior looks like paper (lighter than the surroundings, few strong edges inside once the text is closed away). This adds an assumption (dark documents would need a flag), so it must be re-evaluated on fresh seeds, not on the ones reported here.
- Use the Lab 8 calibration (once redone, see P08) to pass a measured `--focal-px` and undistort the photo first.
- Dewarping of curved pages (fit a cylinder model to the text lines).
- A small interactive corner editor (drag the four corners) for the cases the detector refuses.
- Speed up the Hough stage by pruning line pairs with too little separation before forming quadrilaterals.

## 15. Technical observations

- **"Robust" heuristics need to match what the algorithm actually compares.** The popular median-based auto-Canny rule failed exactly on the low-contrast scenes it was supposed to help, because it scales thresholds with intensity while Canny thresholds gradients.
- **Edge support is not evidence of a page on a textured background.** The first version produced confident wrong answers on wood grain; asking what a page edge physically looks like (consistent contrast, a sharp step) removed them without hurting other cases.
- **Library assumptions are worth testing.** `cv2.HoughLines` output was not ordered by votes in this OpenCV version, which silently pushed the real page sides to the end of the list on busy backgrounds.
- **A detector that can say "no" is more useful than one that always answers, but refusing is not enough on its own.** On the tuning scenes, every failure was a refusal. On held-out scenes with a new condition (hard shadows), the detector gave confident wrong answers. Testing on conditions that were never tuned for is what exposed this.
- **Synthetic success did not transfer to real photos.** 191/200 on synthetic scenes became 0/28 on the first real page photos, because the photos contained something the generator never made (paper lying on paper, the page filling the frame). A simple geometric sanity check (does the result have a document's shape?) removed most confident wrong answers on both real and synthetic data, but it only turns wrong answers into refusals; it does not find the page.
- **Measure before claiming.** The plan assumed shadow flattening mainly improves black-and-white output. On soft shadows it does not; it matters for gray/colour output and for hard shadows, after the closing fix.

## What I learned

<!-- TODO (author): two sentences in your own words, as the Portfolio Guide's README template asks.
     Write it after you have run the scanner on your own photos. -->
_To be written by the author after testing on real photos._

---
CSE381/CSE5635 Computer Vision — MSA University
