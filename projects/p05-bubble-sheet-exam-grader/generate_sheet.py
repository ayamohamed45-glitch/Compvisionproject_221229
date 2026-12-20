
import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Answer sheet settings
answer_key = ["B", "A", "C", "D", "B"]
options = ["A", "B", "C", "D"]

# Generate an answer sheet
def generate_sheet(student_answers, filename):

    image = np.ones((900, 700, 3), dtype=np.uint8) * 255

    cv2.putText(image, "MULTIPLE CHOICE EXAM",
                (130, 60), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 0), 2)

    cv2.putText(image, "Student Name: Aya",
                (60, 120), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 2)

    cv2.putText(image, "Choose ONE answer for each question",
                (60, 165), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 1)

    start_y = 260
    row_gap = 110
    start_x = 220
    col_gap = 100

    for question in range(5):

        y = start_y + question * row_gap

        cv2.putText(image, f"Q{question + 1}",
                    (80, y + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2)

        for option_index, option in enumerate(options):

            x = start_x + option_index * col_gap

            cv2.putText(image, option,
                        (x - 8, y - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1)

            cv2.circle(image, (x, y), 22, (0, 0, 0), 2)

            if option == student_answers[question]:
                cv2.circle(image, (x, y), 15, (0, 0, 0), -1)

    output_path = os.path.join(IMAGE_FOLDER, filename)
    cv2.imwrite(output_path, image)

    print("Generated:", filename)


# Test 1: All answers correct
correct_answers = ["B", "A", "C", "D", "B"]

# Test 2: Mix of correct and incorrect answers
mixed_answers = ["A", "A", "D", "D", "C"]

generate_sheet(correct_answers, "answer_sheet.jpg")
generate_sheet(mixed_answers, "answer_sheet_mixed.jpg")

print("\nBoth answer sheets generated successfully!")
