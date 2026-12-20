# P05 – Bubble Sheet Exam Grader

## 1. Project Overview

This project is a Computer Vision application developed using Python and OpenCV. It reads multiple-choice answer sheets, detects selected bubbles, compares student answers with a predefined answer key, and calculates the final score.

## 2. Project Objectives

- Generate multiple-choice answer sheets.
- Detect filled bubbles.
- Identify the selected answer for each question.
- Compare student answers with the answer key.
- Calculate the final score and percentage.
- Save and compare graded answer sheets.

## 3. Computer Vision Techniques

1. **Grayscale Conversion:** Converts the answer sheet into grayscale.
2. **Image Thresholding:** Separates dark marks from the white background.
3. **Region of Interest (ROI):** Examines the area inside each bubble.
4. **Pixel Intensity Analysis:** Measures filled pixels to identify selected answers.
5. **Answer Comparison:** Compares detected answers with the predefined answer key.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

The project uses two synthetically generated multiple-choice answer sheets. Each contains five questions with four options per question.

Two scenarios are tested:
- An answer sheet with all correct answers.
- An answer sheet containing both correct and incorrect answers.

## 6. Project Structure

```text
p05-bubble-sheet-exam-grader/
│
├── images/
│   ├── answer_sheet.jpg
│   └── answer_sheet_mixed.jpg
│
├── output/
│   ├── graded_correct_sheet.jpg
│   └── graded_mixed_sheet.jpg
│
├── generate_sheet.py
├── exam_grader.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate both answer sheets:

```bash
python generate_sheet.py
```

Run the automatic grader:

```bash
python exam_grader.py
```

## 8. Results

The program was tested using two different answer sheets.

### Test 1: All Correct Answers

![All Correct Answers](output/graded_correct_sheet.jpg)

- Correct answers: 5
- Incorrect answers: 0
- Final score: **5/5 (100%)**

### Test 2: Mixed Correct and Incorrect Answers

![Mixed Answers](output/graded_mixed_sheet.jpg)

- Correct answers: 2
- Incorrect answers: 3
- Final score: **2/5 (40%)**

### Results Comparison

| Test | Score | Percentage |
|---|---:|---:|
| All-correct sheet | 5/5 | 100% |
| Mixed-answer sheet | 2/5 | 40% |

## 9. Project Status

**Completed – Basic Prototype**

The system successfully demonstrates bubble detection, answer identification, automatic grading, and score calculation across two different answer patterns.

## 10. Limitations

- Uses fixed bubble coordinates.
- Designed for the generated answer sheet layout.
- Has not been tested with real examination sheet photographs.
- Multiple selections and ambiguous markings are not fully handled.

## 11. Future Improvements

- Automatically detect and rectify answer sheets.
- Support different answer sheet layouts.
- Detect blank and multiple-marked answers.
- Improve detection under different lighting conditions.
- Process multiple examination sheets automatically.