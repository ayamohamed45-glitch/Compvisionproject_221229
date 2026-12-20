from PIL import Image, ImageDraw, ImageFont
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "dataset")

# Arabic characters for the recognition experiment
characters = ["ا", "ب", "ت", "ث", "ج"]

# Try to use an Arabic-compatible Windows font
FONT_PATH = r"C:\Windows\Fonts\arial.ttf"

if not os.path.exists(FONT_PATH):
    raise FileNotFoundError("Arial font was not found on this computer.")

font = ImageFont.truetype(FONT_PATH, 80)

for character in characters:

    character_folder = os.path.join(DATA_FOLDER, character)
    os.makedirs(character_folder, exist_ok=True)

    for i in range(30):

        # Create a white image
        image = Image.new("L", (120, 120), 255)
        draw = ImageDraw.Draw(image)

        # Slight position variation
        x = random.randint(15, 25)
        y = random.randint(10, 25)

        # Draw the Arabic character
        draw.text((x, y), character, font=font, fill=0)

        # Save the image
        image_path = os.path.join(
            character_folder,
            f"sample_{i}.png"
        )

        image.save(image_path)

print("Arabic character dataset generated successfully!")

for character in characters:
    print(character, "- 30 images")