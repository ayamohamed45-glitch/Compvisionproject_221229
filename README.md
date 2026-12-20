# CSE381/CSE5635 Computer Vision — Project Portfolio

An undergraduate computer vision portfolio developed for CSE381/CSE5635 at MSA University, Faculty of Engineering, Computer Systems Engineering Department.

This repository contains **18 independent computer vision projects**, covering image processing, feature detection, geometric transformations, machine learning, image classification, object detection, and visual analysis.

Each project has its own folder containing its source code, requirements, documentation, and generated results.

## Projects

**Status key:**
- `Implemented · Tested` — The prototype was implemented and successfully executed.
- `Synthetic data` — Results were obtained using computer-generated demonstration data.
- `Awaiting real-world validation` — The prototype has not yet been evaluated on representative real-world data.

| # | Project | Main techniques | Status |
|---|---|---|---|
| 01 | [Automatic Document & ID Scanner](projects/p01-document-scanner/) | Canny, contour detection, perspective transformation, adaptive thresholding | Implemented · Tested |
| 02 | [Ring-Road Lane & Vehicle-Edge Detector](projects/p02-lane-vehicle-edge-detector/) | Grayscale, Gaussian blur, Canny, ROI masking, HoughLinesP | Implemented · Tested · Synthetic data |
| 03 | [Landmark & Campus Panorama Stitcher](projects/p03-campus-panorama-stitcher/) | ORB features, feature matching, ratio test, RANSAC homography, image stitching | Implemented · Tested · Synthetic data |
| 04 | [Egyptian Currency Coin Counter & Sorter](projects/p04-egyptian-coin-counter/) | Gaussian blur, HoughCircles, radius-based denomination estimation | Implemented · Tested · Synthetic data |
| 05 | [Automated Bubble-Sheet Exam Grader](projects/p05-bubble-sheet-exam-grader/) | Image thresholding, bubble analysis, answer-key comparison, score calculation | Implemented · Tested · Synthetic data |
| 06 | [Sports Court Line Detector](projects/p06-sports-court-line-detector/) | Canny edges, HoughLinesP, line detection and visualization | Implemented · Tested · Synthetic data |
| 07 | [Smart Parking Occupancy Counter](projects/p07-smart-parking-occupancy/) | Region-based image analysis, brightness thresholding, occupancy classification | Implemented · Tested · Synthetic data |
| 08 | [Photogrammetric Fruit & Produce Sizer](projects/p08-photogrammetric-fruit-sizer/) | HSV segmentation, contour detection, reference-based pixel measurement | Implemented · Tested · Synthetic data |
| 09 | [Pilgrim ID & Luggage-Tag Rectifier](projects/p09-pilgrim-id-tag-rectifier/) | Canny, contour detection, homography, perspective correction, CLAHE | Implemented · Tested · Synthetic data |
| 10 | [Multi-Exposure HDR Fusion](projects/p10-hdr-image-fusion/) | Exposure fusion using OpenCV Mertens merging | Implemented · Tested · Synthetic data |
| 11 | [Build-Your-Own Image Processor](projects/p11-custom-image-processor/) | Brightness, contrast, grayscale, Gaussian blur, edge detection, gamma correction | Implemented · Tested |
| 12 | [AR Museum & Campus Exhibit Guide](projects/p12-ar-museum-campus-guide/) | Square-marker detection, solvePnP, 3D axis projection | Implemented · Tested · Synthetic data |
| 13 | [Crop Leaf-Disease Classifier](projects/p13-crop-leaf-disease-classifier/) | HSV feature extraction, KNN classification, confusion matrix | Implemented · Tested · Synthetic data |
| 14 | [Arabic OCR Character Classifier](projects/p14-arabic-ocr-classifier/) | Image preprocessing, character classification, KNN, confusion matrix | Implemented · Tested · Synthetic data |
| 15 | [Deepfake Frame Classification Prototype](projects/p15-deepfake-frame-detector/) | HSV color features, red-region detection, KNN classification | Implemented · Tested · Synthetic data |
| 16 | [Cairo Vehicle Counter](projects/p16-cairo-vehicle-counter/) | HSV color segmentation, morphology, contour detection, virtual line crossing | Implemented · Tested · Synthetic video |
| 17 | [Crowd Density Estimator](projects/p17-crowd-density-estimator/) | Thresholding, connected components, density classification, heatmap visualization | Implemented · Tested · Synthetic data |
| 18 | [Medical Imaging Classifier](projects/p18-medical-imaging-classifier/) | Grayscale preprocessing, intensity feature extraction, KNN classification | Implemented · Tested · Synthetic data |

## Selected Experimental Results

The following results were obtained during testing of the current prototypes:

| Project | Experiment | Result |
|---|---|---|
| P04 | Generated coin image | 7 coins detected; estimated total: EGP 4.50 |
| P05 | Generated answer sheets | 100% and 40% scores on two test sheets |
| P06 | Generated sports court | 23 line segments detected |
| P07 | Generated parking scene | 4 occupied and 4 available spaces |
| P08 | Generated fruit image | 5 fruits measured |
| P13 | Small synthetic leaf dataset | 100% accuracy on 10 test images |
| P14 | Generated Arabic character dataset | 71.05% accuracy on 38 test images |
| P15 | Synthetic manipulated-image dataset | 100% accuracy on 15 test images |
| P16 | Generated traffic video | 3 vehicles counted |
| P17 | Three generated crowd scenes | All three density categories classified correctly |
| P18 | Synthetic medical-image dataset | 100% accuracy on 15 test images |

These results describe individual controlled experiments. They should not be interpreted as real-world performance guarantees.

## Repository Structure

```text
Compvisionproject_221229/
│
├── projects/
│   ├── p01-document-scanner/
│   ├── p02-lane-vehicle-edge-detector/
│   ├── p03-campus-panorama-stitcher/
│   ├── p04-egyptian-coin-counter/
│   ├── p05-bubble-sheet-exam-grader/
│   ├── p06-sports-court-line-detector/
│   ├── p07-smart-parking-occupancy/
│   ├── p08-photogrammetric-fruit-sizer/
│   ├── p09-pilgrim-id-tag-rectifier/
│   ├── p10-hdr-image-fusion/
│   ├── p11-custom-image-processor/
│   ├── p12-ar-museum-campus-guide/
│   ├── p13-crop-leaf-disease-classifier/
│   ├── p14-arabic-ocr-classifier/
│   ├── p15-deepfake-frame-detector/
│   ├── p16-cairo-vehicle-counter/
│   ├── p17-crowd-density-estimator/
│   └── p18-medical-imaging-classifier/
│
├── docs/
├── PORTFOLIO_RULES.md
├── LICENSE
└── README.md
```

## How to Run a Project

Each project has its own `requirements.txt` and README with project-specific instructions.

General example:

```bash
git clone https://github.com/ayamohamed45-glitch/Compvisionproject_221229.git

cd Compvisionproject_221229

cd projects/p01-document-scanner

pip install -r requirements.txt
```

Follow the individual project's README to generate its input data and execute its Python scripts.

## Data and Evaluation Policy

Several projects use computer-generated images and videos to demonstrate their computer vision pipelines in controlled conditions.

Synthetic datasets are used for learning, implementation, and initial testing. Results from these datasets do not establish performance on real-world images, videos, or medical data.

Each project README documents its data source, implementation, experimental results, and limitations.

## Technologies

- Python
- OpenCV
- NumPy
- Scikit-learn
- Image Processing
- Computer Vision
- Machine Learning

## Academic Context

**Course:** CSE381/CSE5635 — Computer Vision  
**University:** MSA University  
**Faculty:** Faculty of Engineering  
**Department:** Computer Systems Engineering

---

Developed as an undergraduate computer vision project portfolio.
