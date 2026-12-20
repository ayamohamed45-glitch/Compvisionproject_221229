import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_FOLDER = os.path.join(BASE_DIR, "images")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Correct answer key
answer_key = ["B", "A", "C", "D", "B"]
options = ["A", "B", "C", "D"]

# Bubble positions
start_y = 260
row_gap = 110
start_x = 220
col_gap = 100


def grade_sheet(filename, output_filename):

    image_path = os.path.join(IMAGE_FOLDER, filename)
    image = cv2.imread(image_path)

    if image is None:
        print("Could not load:", filename)
        return None

    result = image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, threshold = cv2.threshold(
        gray, 120, 255, cv2.THRESH_BINARY_INV
    )

    student_answers = []
    score = 0

    for question in range(5):

        y = start_y + question * row_gap
        bubble_values = []

        for option_index in range(4):

            x = start_x + option_index * col_gap

            roi = threshold[
                y - 10:y + 11,
                x - 10:x + 11
            ]

            filled_pixels = cv2.countNonZero(roi)
            bubble_values.append(filled_pixels)

        selected_index = int(np.argmax(bubble_values))

        if bubble_values[selected_index] > 100:
            student_answer = options[selected_index]
        else:
            student_answer = "Blank"

        student_answers.append(student_answer)

        if student_answer == answer_key[question]:
            score += 1
            color = (0, 180, 0)
        else:
            color = (0, 0, 255)

        if student_answer != "Blank":

            x = start_x + selected_index * col_gap

            cv2.circle(
                result,
                (x, y),
                27,
                color,
                3
            )

    # Print individual results
    print("\nResults for:", filename)
    print("-----------------------------")

    for i in range(5):

        status = (
            "Correct" if student_answers[i] == answer_key[i]
            else "Incorrect"
        )

        print(
            f"Q{i + 1}: Student = {student_answers[i]}, "
            f"Correct = {answer_key[i]} - {status}"
        )

    percentage = (score / 5) * 100

    print("-----------------------------")
    print("Score:", score, "/ 5")
    print("Percentage:", percentage, "%")

    # Save graded image
    output_path = os.path.join(
        OUTPUT_FOLDER, output_filename
    )

    cv2.imwrite(output_path, result)

    print("Saved:", output_filename)

    return score


# Grade both answer sheets
print("================================")
print("       AUTOMATIC EXAM GRADER")
print("================================")

score1 = grade_sheet(
    "answer_sheet.jpg",
    "graded_correct_sheet.jpg"
)

score2 = grade_sheet(
    "answer_sheet_mixed.jpg",
    "graded_mixed_sheet.jpg"
)

# Compare results
if score1 is not None and score2 is not None:

    print("\n================================")
    print("         FINAL COMPARISON")
    print("================================")

    print("All-correct sheet:", score1, "/ 5")
    print("Mixed-answer sheet:", score2, "/ 5")

    print("\nBoth answer sheets were graded successfully!")
