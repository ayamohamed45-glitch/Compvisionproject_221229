# Stage 1 — Portfolio Analysis and Implementation Plan

CSE381/CSE5635 Computer Vision portfolio, MSA University.
Status: **proposal awaiting approval**. No project code has been written yet.

Sources read for this plan:

| Source | What it gave us |
|---|---|
| *Capstone & Portfolio Project Catalog* (5 pages) | The 18 project briefs: problem, pipeline, data, difficulty, stretch goal |
| *Student Portfolio & GitHub Strategy* (3 pages) | Repository checklist, README template, the "key metric in one line" rule, MIT licence, no secrets/personal data |
| Lab handouts: Labs 1, 2, 3, 5, 6, 7, 8, 9, 10 | The exact course versions of each algorithm (Harris, SIFT + ratio test, RANSAC panorama, Zhang calibration, ISP, kNN/softmax) |
| Your submitted lab PDFs, Labs 1–10 (screenshots of Colab) | Code you already wrote and can reuse, plus issues worth fixing (see §5) |

---

## 1. Gaps and inconsistencies in the supplied material

These are stated here so that nothing is silently invented later.

1. **No handout for Lab 4** (Canny + Hough lines + HoughCircles + lane detector). I only have your submission, which shows the tasks clearly enough to reuse.
2. **No material for Labs 11–13 / Weeks 11–14.** The catalog leans on these for projects 7 and 13–18: "colour/texture features + kNN (Week 11)", "frozen backbone + occlusion maps (Week 12)", "MOG2 + morphology (Week 13)", "segmentation, connected components, IoU/Dice (Week 14)". I know these techniques, but I don't know the exact course versions (which backbone, which occlusion-map recipe, which segmentation methods the IoU table compared). **If you have those handouts, please upload them before we reach Tier 3.**
3. **The lab numbering differs between the two documents.** The Portfolio Guide says "Labs 1–4: filtering, pyramids, Canny+Hough, Harris, SIFT", but in the handouts Harris is Lab 5, SIFT/ORB is Lab 6, the panorama is Lab 7, calibration is Lab 8 and the ISP is Lab 9. I'll follow the handouts.
4. **The Portfolio Guide describes 4 milestone repositories built from labs, while your instructions ask for 18 catalog projects in one repository.** I'm following your instructions (one repository, 18 projects). The guide's per-repository checklist (README, requirements, .gitignore, ≥2 files, LICENSE, no secrets) is applied to each project folder. **Please confirm with your TA that a single repository is acceptable.**
5. **The catalog sizes many projects for 2–3 people and 6–8 weeks.** You're doing all 18 alone. For the Tier 3 projects, I'll keep the full required pipeline and the evaluation but limit the dataset size and training budget (CPU only, see §6). Each README will state that scope honestly.
6. **The course code is written three ways:** CSE381/CSE5635 in the catalog, "CSE5636 Advanced AI" in your lab headers and CSE5635 in the handouts. I'll use **CSE381/CSE5635** unless you tell me otherwise.

---

## 2. Project-by-project analysis

Each entry lists the required pipeline (from the catalog), the data source, the stretch goal and my proposed improvement. Every proposed improvement is tied to a real weakness of the basic pipeline, so none of it is decoration.

Legend for "Data": 📷 = you must capture it · 🌐 = public dataset · 🧪 = synthetic data allowed for unit tests only (always labelled as synthetic).

### Tier 1 — Foundational

#### P01 · Automatic Document & ID Scanner
- **Required pipeline:** Canny → contour / 4-corner detection → homography → `warpPerspective` → adaptive threshold.
- **Stretch goal:** find the corners without clicks using Hough-line intersections of the page edges; batch-process a folder into a searchable PDF.
- **Data:** 📷 30–50 phone photos of printed pages and ID-style cards at different angles and lighting.
- **Course link:** Lab 4 (Canny/Hough) and Lab 7 (homography/warp).
- **Proposed improvement:**
  - **Two-strategy corner finder.** Try the contour → `approxPolyDP` quadrilateral first. If that fails, which happens with a busy background or a page corner cut off by the frame, fall back to Hough-line intersection. The output records which strategy succeeded.
  - **Shadow-flattening step before thresholding.** Divide the page by a blurred background estimate, then threshold. Phone photos almost always have a hand or phone shadow, and plain adaptive thresholding turns that shadow into black blotches.
  - **Self-checking metric that needs no ground truth.** An A4 page must come out with a 1.414 aspect ratio and 90° corners. Measuring this deviation on every scan gives a real rectification-quality number for the README.
- **Searchable PDF:** this needs OCR (Tesseract). Tesseract is an external program, so this step will be optional (see §6).

#### P02 · Ring-Road Lane & Vehicle-Edge Detector
- **Required pipeline:** grayscale + blur → Canny → trapezoidal ROI → `HoughLinesP` → slope-based left/right split → temporal smoothing.
- **Stretch goal:** lane-departure warning (offset from lane centre); robustness report across day and night clips.
- **Data:** 📷 dashcam-style clips from Cairo roads (preferred), or 🌐 a public dashcam dataset.
- **Course link:** your Lab 4 `detect_lanes()` already does the first five stages.
- **Proposed improvement:**
  - **Colour mask on top of edges.** Many Egyptian roads have faded white and yellow paint. A colour mask in HLS space, combined with the Canny edges, keeps markings that Canny alone loses.
  - **Smoothing that knows when to distrust a frame.** Each frame's lane line is weighted by how many Hough segments supported it. A sudden slope jump is rejected and the previous estimate is held, so one bad frame doesn't make the overlay jump.
  - **Honest evaluation.** About 100 frames per condition (day, night, worn markings) are hand-labelled as lane correct, wrong or missed. The README reports detection rate per condition rather than only a demo GIF.

#### P03 · Landmark & Campus Panorama Stitcher
- **Required pipeline:** SIFT/ORB detection and matching → ratio test → RANSAC homography → inverse warping → multi-band or feather blending across 3 or more images.
- **Stretch goal:** N-image stitching with automatic ordering.
- **Data:** 📷 at least 2 photo series (5–8 photos each) of an Egyptian landmark or the MSA campus, about 40% overlap, rotating in place.
- **Course link:** Lab 6 (SIFT/ORB) and Lab 7 (your 2-image panorama with distance-transform feathering).
- **Proposed improvement:**
  - **Automatic ordering.** Match all pairs of photos, build a graph weighted by RANSAC inlier counts, and take its maximum spanning tree. This gives the order and the reference image even if the files are shuffled.
  - **Cylindrical warping.** With more than 3 images, plain homographies stretch the outer images badly. Projecting onto a cylinder fixes this, and it reuses the focal length `fx` you measured in Lab 7 and calibrated in Lab 8, which ties three labs together.
  - **Blending comparison.** Feather blending vs Laplacian-pyramid multi-band blending (from the Lab 3 challenge), compared using a measured seam-error number in the overlap regions plus close-up crops.

#### P04 · Egyptian Currency Coin Counter & Sorter
- **Required pipeline:** Gaussian blur → HoughCircles → radius-based denomination binning, calibrated against a reference object in the frame → total value.
- **Stretch goal:** a colour or texture check to separate denominations of similar size.
- **Data:** 📷 photos of real Egyptian coins on a plain background, with varied counts, arrangements, touching coins and both faces.
- **Course link:** your Lab 4 HoughCircles task. That result found 58 circles on a pile of overlapping coins, which is exactly the failure this project must handle.
- **Proposed improvement:**
  - **Reference square for scale and tilt.** Print a reference square of known size (or an ArUco marker). It gives millimetres per pixel and corrects a slightly tilted camera, so binning uses real diameters in mm, not pixel radii.
  - **Duplicate-circle suppression and an "uncertain" bin.** Remove overlapping circle detections, and put coins whose diameter lies between two classes into an "uncertain" bin instead of guessing.
  - **Colour check.** Compare hue and saturation inside the coin against its rim, to separate coins whose diameters are close.
  - **Evaluation.** A confusion matrix over all labelled coins, plus the error in total value in EGP per photo.
- ⚠️ I won't hard-code coin diameters from memory. **You'll need to measure your actual coins with a ruler or caliper** (see the capture checklist).

#### P05 · Automated Bubble-Sheet Exam Grader
- **Required pipeline:** rectify the sheet with a homography from 4 corner markers → adaptive threshold → bubble contours → fill ratio per bubble → compare with the answer key → per-student score and item analysis (facility per question).
- **Stretch goal:** flag sheets with multiple or ambiguous marks for manual review.
- **Data:** 📷 a bubble sheet that **I'll design and generate as a printable PDF**, filled in by volunteers (10–20 sheets).
- **Proposed improvement:**
  - **Fill threshold learned from each sheet.** Fill ratios are bimodal (empty vs filled), so Otsu's method on each sheet's own histogram chooses the cut-off. This copes with pencil vs pen and light vs dark scans.
  - **Three-way decision per question:** answered, blank, or *needs review*. Review covers two marks, a half-erased mark, or a mark between the two clusters. Flagged items go into a CSV for the examiner.
  - **Item analysis.** Facility index plus a discrimination index (top 27% vs bottom 27%), which is what an examiner actually uses to spot bad questions.
  - **Ground-truth evaluation.** Volunteers write down their intended answers, so we can report bubble-level accuracy and the false-flag rate.

#### P06 · Sports Court Line Detector & Top-Down Tactical View
- **Required pipeline:** colour/edge line segmentation → Hough lines → match the lines to a known court template → homography → top-down warp.
- **Stretch goal:** click a player's or the ball's position and project it onto the top-down view.
- **Data:** 📷 photos of a campus futsal or basketball court from the stands, from 3–4 viewpoints, plus 1–2 short clips.
- **Proposed improvement:**
  - **Line clustering and template matching.** Group the Hough lines into two families (along the court and across it), intersect them, and RANSAC-match the intersections to the court template's line crossings.
  - **Accuracy check against a manual baseline.** Click 4 known points by hand to get a reference homography, and report the automatic homography's reprojection error relative to it.
  - **Stretch goal done properly.** Clicked positions across several frames are drawn as a movement trail on the tactical board.
- **Need from you:** which court (futsal or basketball) and its real dimensions. If the court markings don't follow the official layout, we measure them.

### Tier 2 — Intermediate

#### P07 · Smart Parking Occupancy Counter
- **Required pipeline:** one-time calibration and bay ROI definition → MOG2 *or* edge density per bay → per-bay occupancy → temporal smoothing.
- **Stretch goal:** log occupancy over a day and plot an occupancy-rate chart.
- **Data:** 📷 a fixed-camera time-lapse of a campus car park (recommended: 1 photo per minute for several hours), or 🌐 the PKLot dataset (CC BY 4.0).
- **Proposed improvement:**
  - **Compare the two catalog methods head to head.** MOG2 slowly absorbs a car that stays parked into the background, so a parked car turns "empty". Edge density per bay doesn't have this problem but is fooled by shadows. Showing both with per-bay accuracy is more informative than picking one silently.
  - **Hysteresis smoothing.** A bay only changes state after N consistent frames, which removes flicker when people walk past.
  - **Small bay-editor tool.** Click the polygon corners once and save them to JSON.

#### P08 · Photogrammetric Fruit & Produce Sizer
- **Required pipeline:** camera calibration → produce on a plane with a reference object → segmentation (Otsu/GrabCut) → back-projection to real size via the calibrated plane.
- **Stretch goal:** ripeness or grade classification by colour.
- **Data:** 📷 fruit (dates, tomatoes, oranges, guavas…) on the printed checkerboard, plus caliper measurements of each fruit as ground truth.
- **Course link:** Lab 8 Task 5 measures size by intersecting rays with the board plane. That's the same method.
- **Proposed improvement:**
  - **Fix the Lab 8 failure.** Your Lab 8 measurement gave 152 mm for an 86 mm card, a 77% error (see §5). Diagnosing and fixing this is a real engineering story for the README.
  - **Measure from the fitted shape, not clicked points.** Fit an ellipse to the segmented outline to get major and minor axes in mm automatically. Also correct for height: the fruit's widest part sits above the board, and that offset biases the measurement if ignored.
  - **Grade by size class plus colour.** Size class plus a hue-based ripeness score, and a measurement-error table against the caliper values.

#### P09 · Pilgrim ID & Luggage-Tag Rectifier
- **Required pipeline:** homography rectification (reusing P01) → ISP-style correction (white balance + CLAHE) → readable output before any OCR.
- **Stretch goal:** run the output through Tesseract OCR and report character accuracy.
- **Data:** 📷 **mock** ID cards and luggage tags with fake names and numbers, which I can design as printable templates, photographed outdoors in harsh sun and shadow. ⚠️ No real ID documents, for privacy (the Portfolio Guide explicitly forbids committing personal data).
- **Proposed improvement:**
  - **Ablation study.** Measure OCR character error rate after each stage: raw → rectified → +white balance → +CLAHE → +shadow flattening. This shows which stage actually helps.
  - **White balance from the card itself.** Use the tag's own white border as a known reference, compared against Gray World. This reuses your Lab 9 observation that Gray World fails on scenes dominated by one colour.

#### P10 · Multi-Exposure HDR Fusion for Harsh Desert Lighting
- **Required pipeline:** 3–5 exposure bracket → linearise (undo gamma) → weighted merge → tone-map to 8-bit.
- **Stretch goal:** ghost removal for slight motion between exposures.
- **Data:** 📷 3–5 bracketed shots of high-contrast outdoor scenes (sun and shade), with EXIF exposure times kept, using a tripod or a steady surface.
- **Proposed improvement:**
  - **Implement the merge ourselves.** Hat-weighted merge in linear space, with our own tone-mapping (global Reinhard plus a local variant). Compare against OpenCV's Debevec merge and Mertens exposure fusion as references, not replacements.
  - **Alignment for hand-held brackets.** Median-threshold-bitmap alignment before merging.
  - **Ghost mask.** Pixels that disagree with the reference exposure after normalising for exposure are taken from one exposure only.
  - **Metrics.** Percentage of clipped pixels before and after, and detail (gradient energy) recovered in shadow and highlight regions.

#### P11 · Build-Your-Own-ISP Demo
- **Required pipeline:** the Lab 9 pipeline (black level → demosaic → white balance → gamma) behind a Streamlit/Gradio app with a slider to step through stages.
- **Stretch goal:** side-by-side comparison with the phone's own JPEG.
- **Data:** 📷 DNG RAW files from your phone (Pro/RAW mode) together with the phone's JPEG of the same shot, plus simulated-Bayer samples marked as simulated.
- **Course link:** your Lab 9 submission. It simulated RAW from a JPEG, since the course `raw_scene.npy` wasn't in the zip. There are two fixable issues (see §5).
- **Proposed improvement:**
  - **Real RAW support.** Read your own DNG files with `rawpy`, then apply our pipeline.
  - **Three demosaicing methods.** Bilinear, Malvar–He–Cutler edge-aware, and OpenCV's, with a zoomed artefact viewer.
  - **Three white-balance methods.** Gray World, white patch, and the camera's own as-shot multipliers from the DNG.
  - **Correct RAW simulation.** Invert gamma when simulating Bayer data from JPEGs, so the "washed-out" look from Lab 9 is explained and fixed.

#### P12 · AR Museum & Campus Exhibit Guide
- **Required pipeline:** calibration → detect a planar marker (ArUco or custom) → `solvePnP` → overlay anchored to the marker.
- **Stretch goal:** multiple markers, each with different content.
- **Data:** 📷 video of printed ArUco markers placed at campus spots or exhibit labels, plus a fresh calibration set.
- **Proposed improvement:**
  - **Content in a config file.** Each marker ID maps to a small JSON "exhibit card" (title, text, photo), so the guide can be extended without touching code.
  - **Pose stabilisation.** Temporal filtering of the pose, with jitter measured on a static clip and reported as degrees and mm of standard deviation before and after.
  - **Overlay shows real 3D.** A 3D axis and a box drawn on the marker prove the pose is correct, not just a 2D sticker.

### Tier 3 — Advanced (learned methods)

#### P13 · Egyptian Crop Leaf-Disease Classifier
- **Required pipeline:** classical baseline (colour/texture features + kNN) → transfer-learned CNN (frozen backbone + new head) → report the accuracy difference.
- **Stretch goal:** a Hugging Face Spaces demo.
- **Data:** 🌐 a PlantVillage subset (for example tomato, about 10 classes, CC BY-SA), plus 📷 20–40 local leaf photos for a realism check.
- **Proposed improvement:**
  - **Domain-gap experiment.** PlantVillage photos are leaves on a plain lab background. Evaluating both models on your own field photos shows how much accuracy drops. That's the result that matters for a real farmer, and it's reported honestly.
  - **Interpretable baseline features.** Colour histogram in HSV, plus LBP and GLCM texture, so the baseline itself can be explained.

#### P14 · Arabic OCR Character/Word Classifier
- **Required pipeline:** binarisation → connected-component character segmentation → transfer-learned CNN.
- **Stretch goal:** full-word reader with word-level accuracy.
- **Data:** 🌐 AHCD (16,800 isolated handwritten characters, 28 classes; Hijja is also possible), plus 📷 your own handwriting on a grid sheet I'll design, plus printed Arabic samples.
- **Proposed improvement:**
  - **Arabic-aware segmentation.** Arabic letter dots (ب ت ث ن ي…) are separate connected components. Merging each dot with the letter body above or below it is essential, and a generic tutorial wouldn't do it.
  - **Template sheet for self-captured data.** Auto-cropped grid cells give a genuine test set of your own handwriting.
- ⚠️ **Honest limitation:** joined cursive script can't be segmented reliably with connected components. The word-level stretch goal will use words written with separated letters, and the README will say so.

#### P15 · Deepfake / Face-Swap Frame Detector
- **Required pipeline:** face detection and crop → transfer-learned real/fake CNN → frame-level prediction, then video-level majority vote.
- **Stretch goal:** Grad-CAM or occlusion map.
- **Data:** 🌐 the hard part. FaceForensics++ and Celeb-DF need a signed access request; DFDC is very large. **This needs your decision** (see §4).
- **Proposed improvement:**
  - **Video-level aggregation compared.** Majority vote vs mean probability vs "top-k most suspicious frames", with video-level accuracy for each.
  - **Robustness test.** Measure accuracy after re-compression (JPEG quality 90 → 50), since social-media compression is how real deepfakes are encountered.

#### P16 · Cairo Junction Vehicle Counter & Classifier
- **Required pipeline:** MOG2 + morphology for detection → CNN on cropped detections for classification → line-crossing counter with per-class tallies.
- **Stretch goal:** rough speed from displacement between frames plus camera geometry.
- **Data:** 📷 junction footage from a fixed elevated point (a footbridge or building), 10–20 minutes, plus a few hundred vehicle crops that you label. The project will include a crop-export and labelling helper.
- **Proposed improvement:**
  - **Simple centroid tracker.** Each vehicle is counted once when it crosses the line, not every frame.
  - **Count accuracy against a manual count** of the same clip.
  - **Speed from the road plane.** A homography from known lane-marking dimensions gives speed in km/h. The README will be clear that this is approximate.
  - **Egyptian vehicle classes.** Microbus and tuk-tuk could be added as classes if the footage has enough examples. These are genuinely Egyptian categories absent from foreign datasets.

#### P17 · Hajj/Umrah Crowd Density Estimator
- **Required pipeline:** classical baseline (edge/texture density) → blob counting or a lightweight CNN density regressor → heat-map overlay with safe / caution / overcrowded thresholds.
- **Stretch goal:** track density over time and flag the *rate* of increase.
- **Data:** 🌐 ShanghaiTech Part B or the Mall dataset for training, plus a properly licensed elevated crowd video for the demo. ⚠️ Footage will not be labelled as Hajj footage unless it actually is.
- **Proposed improvement:**
  - **Calibrated alerts.** People per m² (using a ground-plane homography) rather than raw counts, with thresholds taken from published crowd-safety guidance and cited.
  - **Rate-of-change alarm.** Smoothed derivative of density, as the catalog suggests.
  - **Privacy by design.** The output shows only heat maps, never identities.

#### P18 · Medical Imaging Screening Classifier
- **Required pipeline:** frozen-backbone transfer learning → confusion matrix + precision/recall (class imbalance) → optional occlusion map.
- **Stretch goal:** results split by a second variable.
- **Data:** 🌐 the recommended option is the **Kermany paediatric chest X-ray dataset** (pneumonia vs normal, CC BY 4.0, about 1.2 GB). Its filenames record *bacterial* vs *viral* pneumonia, so the stretch-goal split comes for free. The alternative is APTOS 2019 (severity grades 0–4, Kaggle competition rules, about 10 GB).
- **Proposed improvement:**
  - **Choose the operating point for screening.** Pick the decision threshold for high sensitivity on validation data (missing pneumonia costs more than a false alarm), and report the precision/recall trade-off at that threshold.
  - **Occlusion maps** to check the model looks at the lungs, not at text markers or the edges of the X-ray. This shortcut is a known problem with this dataset.
  - **Clear disclaimer** that this is not a diagnostic device.

---

## 3. Implementation roadmap

One project at a time, with your approval between projects. The order is grouped so that shared work, such as calibration and the homography helpers, is done once and reused. Data-collection lead time also shapes the order: printing and volunteer sheets take days, so the capture checklist should start right away, alongside implementation.

| Order | Project | Why here | Main dependency |
|---|---|---|---|
| 1 | **P01 Document scanner** | Establishes the shared homography/warp code and the project template | Your document photos |
| 2 | **P05 Exam grader** | Reuses P01 rectification. Volunteer sheets take time, so I generate the template early | Printed sheets filled in by volunteers |
| 3 | **P04 Coin counter** | Quick, and builds on Lab 4 | Coin photos + measured diameters |
| 4 | **P03 Panorama** | Builds on Labs 6–7 | Campus/landmark photo series |
| 5 | **P02 Lane detector** | Builds on your Lab 4 `detect_lanes()` | Dashcam clips |
| 6 | **P06 Court view** | Reuses Hough + homography | Court photos + dimensions |
| 7 | **P11 ISP demo** | Builds on Lab 9 | DNG + JPEG pairs |
| 8 | **P10 HDR** | Shares linear-space code with P11 | Exposure brackets |
| 9 | **P09 Tag rectifier** | Reuses P01 + P11 white balance | Mock tags photographed outdoors |
| 10 | **P08 Fruit sizer** | Needs a good recalibration (also used by P12/P16) | Checkerboard calibration + fruit + caliper |
| 11 | **P12 AR guide** | Reuses that calibration | Printed ArUco markers + video |
| 12 | **P07 Parking** | First video/background-modelling project | Car-park time-lapse or PKLot |
| 13 | **P18 Medical** | First learned project; cleanest public dataset | Dataset access (§4) |
| 14 | **P13 Leaf disease** | Same transfer-learning code + classical baseline | PlantVillage + local leaves |
| 15 | **P14 Arabic OCR** | Transfer learning + segmentation | AHCD + your handwriting sheet |
| 16 | **P16 Vehicle counter** | Combines MOG2 (P07) and the classifier (P13/P18) | Junction footage + labelled crops |
| 17 | **P17 Crowd density** | Most open-ended | Crowd dataset access |
| 18 | **P15 Deepfake** | Highest data-access risk, so last | Dataset access request |

You're welcome to reorder; the only hard dependencies are P01 → P09 and the calibration → P08/P12/P16.

**Per-project cycle (as you specified):** analyse → propose solution → list data → implement → test (unit tests on synthetic cases + runs on real data) → curated result figures → README → self-review → commit and push to the Claude branch → wait for your approval.

**Status labels used in the portfolio README:** `Planned` · `Implemented` · `Tested` · `Fully verified` · `Awaiting real-world data` · `Awaiting your input`.

A project can be implemented and tested on synthetic or public samples while it's still awaiting your photos. It is only marked *Fully verified* after it has run on the real data, with the results checked.

---

## 4. Decisions

**Decided by the owner (plan approved):**

| Question | Decision |
|---|---|
| Repository layout | Self-contained project folders (§7) |
| Tier 3 datasets | Request network access to the dataset hosts when Tier 3 starts |
| P15 deepfake data | A smaller openly downloadable dataset, with a note in the README saying so |
| P18 medical data | Kermany paediatric chest X-ray (pneumonia vs normal) |
| P06 court | Basketball |
| Course code in READMEs | "CSE381/CSE5635 Computer Vision", as in the course documents |

Still open: the Labs 11–13 handouts (item 6 below), if you have them.

The original questions, kept for reference:

1. **Repository layout:** self-contained project folders (my recommendation, §7) or a shared utility package?
2. **Network access for datasets.** This cloud session can't reach Kaggle, Hugging Face or Mendeley. For Tier 3 projects, you can either:
   - **(a)** allow those hosts in the environment settings (I can request the change when we get there), or
   - **(b)** download the datasets yourself and upload them.

   TensorFlow/Keras pretrained weights *are* reachable. That's one reason I recommend TensorFlow/Keras over PyTorch, and it also matches Lab 10.
3. **P15 deepfake dataset.** Will you request FaceForensics++ or Celeb-DF access (it takes days to weeks), or should we use a smaller openly downloadable set and say so?
4. **P18 dataset.** Kermany chest X-ray (my recommendation) or APTOS retinopathy?
5. **P06 court type** (futsal or basketball), and whether you can reach it.
6. **Labs 11–13 handouts**, if available.
7. **Course code** to print in the READMEs: CSE381/CSE5635?

---

## 5. Reusable lab work, and issues found in it

Your labs are a good base. These issues are worth fixing in the projects; each makes a good "what I learned" note:

- **Lab 8, measurement error.** You measured 152 mm for an 86 mm card (77% error). The most likely causes, *to be confirmed when we redo it*, are:
  - the measurement photo was a different resolution from the calibration photos (K is resolution-specific; K's principal point ≈ (630, 543) suggests calibration around 1260×1090 px, while the measurement photo appears to be about 960×1280);
  - the printed square size was assumed to be 25 mm without measuring it;
  - the hand-entered endpoint coordinates may not lie on the card's actual edges.

  The RMS of 1.25 px was also above the 1.0 px gate. P08 will start by fixing this.
- **Lab 9, issue 1: washed-out final image.** RAW was simulated by putting sRGB JPEG values (already gamma-encoded) into a Bayer pattern, then gamma was applied again, which washes the image out. The fix is to linearise first (`v ** 2.2`) when simulating.
- **Lab 9, issue 2: wrong demosaic mask.** The mask `R > 0` treats genuinely black pixels as missing; it should be built from the Bayer positions instead.
- **Lab 4, coins.** HoughCircles found 58 circles on a heavily overlapping pile, with duplicates visible. P04 adds duplicate suppression and evaluates on photos where coins don't overlap as well as photos where they do.
- **Lab 7.** The 2-image distance-transform feathering is correct and is reused directly in P03.

---

## 6. Technical risks and dependencies

| Risk | Affects | Mitigation |
|---|---|---|
| **No GPU** (4 CPU cores, 15 GB RAM) | P13–P18 | Frozen MobileNetV2/EfficientNetB0 backbone; train only the head on cached features; modest image sizes. Fine-tuning experiments can run in Colab with a GPU, and each README will say where each number came from |
| **Dataset hosts blocked** (Kaggle, HF, Mendeley) | P07, P13–P18 | Your decision in §4.2; download scripts + `data/README.md` with checksums so the work is reproducible |
| **Dataset licences** | P13–P18 | Licence and citation recorded in every README; no dataset images committed beyond a few allowed samples |
| **Dataset size vs repository size** | All | Datasets gitignored; only small curated samples (< ~5 MB per project) and result figures committed. Trained weights kept small (head only) or attached to a GitHub release |
| **Waiting on your photos and footage** | 15 of 18 projects | Capture checklist provided now, so collection runs in parallel; synthetic test cases keep development moving |
| **Tesseract OCR** is a system program, not a pip package | P01 (searchable PDF), P09 | `apt-get install tesseract-ocr tesseract-ocr-ara`; made optional, so the projects still run without it |
| **Python 3.13 here; Colab uses another version** | All | Exact versions pinned per project; installation tested from a clean virtual environment |
| **OpenCV 5.x is the current release** | All | Pin the version we test with; ArUco and SIFT are in the main package |
| **Privacy** (faces, licence plates, ID cards, medical data) | P09, P15, P16, P17, P18 | Mock IDs only; blur plates/faces in committed media; public medical data only; no personal data in commits |
| **Projects sized for teams, done solo** | Tier 3 | Full pipeline kept, scale reduced and stated honestly |
| **Arabic cursive segmentation** | P14 | Documented limitation; words with separated letters for the word-level test |
| **MOG2 absorbs stationary cars** | P07 | Edge-density comparison is part of the design (§2) |

Core libraries (exact versions pinned per project once tested): `opencv-contrib-python-headless`, `numpy`, `matplotlib`, `scikit-image`, `scikit-learn`, `pillow`, `pytest`; plus, where needed, `rawpy` (P11), `tensorflow` (Tier 3), `streamlit` or `gradio` (P11, P13, maybe P05/P12), `pytesseract` (optional), `img2pdf` (P01).

---

## 7. Recommended repository structure

```
Compvisionproject_221229/
├── README.md                  # portfolio index: one row per project, status, key metric, thumbnail
├── CLAUDE.md                  # working rules for this repository
├── LICENSE                    # MIT (Portfolio Guide recommendation)
├── .gitignore                 # datasets, caches, checkpoints, large media
├── docs/
│   └── planning/              # this plan + data capture checklist
└── projects/
    ├── p01-document-scanner/
    │   ├── README.md          # the 16 required sections
    │   ├── requirements.txt   # pinned versions
    │   ├── scanner/           # algorithm code (no plotting or UI here)
    │   │   ├── corners.py
    │   │   ├── rectify.py
    │   │   └── enhance.py
    │   ├── scan.py            # command-line entry point
    │   ├── app.py             # only where a UI really helps
    │   ├── notebooks/         # optional walkthrough of the stages
    │   ├── data/
    │   │   ├── samples/       # small committed real samples (resized)
    │   │   ├── synthetic/     # generated test cases, clearly labelled
    │   │   └── README.md      # what the data is, its source, licence, how to get the rest
    │   ├── results/           # curated output figures used in the README
    │   └── tests/             # pytest
    ├── p02-lane-detector/
    └── … p18-medical-screening/
```

**Why self-contained folders rather than one shared `utils` package:** each project can be cloned, installed and run on its own, and can later be copied out as a standalone CV repository. That also matches the Portfolio Guide's "3–5 commands from a clean clone" rule. The cost is a few duplicated helper functions (for example `order_corners`). Where a project reuses another's algorithm (P09 using P01's rectification), it gets a copy with a note saying where it came from, rather than an import across folders.

The alternative is a root `cvkit/` package installed with `pip install -e .`. It means less duplication, but every project depends on it, and the guide's "clean clone" commands get longer. I recommend self-contained folders; your call.

The proposed working rules are in `CLAUDE.md`. Everything you need to capture is listed in `docs/planning/data_capture_checklist.md`.
