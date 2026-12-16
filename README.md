# CSE381/CSE5635 Computer Vision — Project Portfolio

Eighteen independent computer-vision projects built for CSE381/CSE5635 Computer Vision at MSA University (Faculty of Engineering, CSE Department). The project briefs come from the course *Capstone & Portfolio Project Catalog*.

Each project lives in its own folder under `projects/`, with its own README, pinned requirements, tests and results, so any one of them can be cloned and run on its own.

## Projects

Status labels: `Planned` · `Implemented` · `Tested` · `Fully verified` · `Awaiting real-world data` · `Awaiting your input`

| # | Project | Core techniques | Status |
|---|---|---|---|
| 01 | [Automatic Document & ID Scanner](projects/p01-document-scanner/) | Canny, contours, Hough lines, homography, adaptive threshold | Tested · Awaiting real-world data |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | Canny, ROI, HoughLinesP, temporal smoothing | Planned |
| 03 | Landmark & Campus Panorama Stitcher | SIFT/ORB, RANSAC, warping, multi-band blending | Planned |
| 04 | Egyptian Currency Coin Counter & Sorter | HoughCircles, metric calibration | Planned |
| 05 | Automated Bubble-Sheet Exam Grader | Homography, adaptive threshold, contour analysis | Planned |
| 06 | Basketball Court Line Detector & Top-Down Tactical View | Hough lines, template matching, homography | Planned |
| 07 | Smart Parking Occupancy Counter | MOG2, edge density, temporal smoothing | Planned |
| 08 | Photogrammetric Fruit & Produce Sizer | Camera calibration, segmentation, plane back-projection | Planned |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Homography, white balance, CLAHE, OCR | Planned |
| 10 | Multi-Exposure HDR Fusion for Harsh Desert Lighting | Linearisation, weighted merge, tone mapping | Planned |
| 11 | Build-Your-Own-ISP Demo | Black level, demosaicing, white balance, gamma | Planned |
| 12 | AR Museum & Campus Exhibit Guide | ArUco, solvePnP, pose overlay | Planned |
| 13 | Egyptian Crop Leaf-Disease Classifier | Colour/texture features + kNN, transfer learning | Planned |
| 14 | Arabic OCR Character/Word Classifier | Binarisation, connected components, CNN | Planned |
| 15 | Deepfake / Face-Swap Frame Detector | Face cropping, transfer learning, video-level voting | Planned |
| 16 | Cairo Junction Vehicle Counter & Classifier | MOG2, morphology, tracking, CNN classification | Planned |
| 17 | Hajj/Umrah Crowd Density Estimator | Texture density, density regression, heat maps | Planned |
| 18 | Medical Imaging Screening Classifier | Transfer learning, imbalance-aware evaluation | Planned |

## Repository layout

```
projects/pNN-name/   one self-contained project (README, requirements.txt, code, tests, results)
docs/planning/       Stage 1 analysis, roadmap and data-capture checklist
CLAUDE.md            working rules for this repository
```

## Running a project

Each project's README has exact commands. The general pattern is:

```bash
cd projects/p01-document-scanner
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Data policy

Real photographs captured for each project come first, then documented public datasets, then synthetic samples for controlled tests. Synthetic samples are always stored in `data/synthetic/` and labelled as synthetic. Datasets and raw captures are not committed; each project's `data/README.md` explains how to obtain them.

---
CSE381/CSE5635 Computer Vision — MSA University · Course Instructor: Prof. Ghada Abdelhady · TA: Eng. Youmna Ahmed
