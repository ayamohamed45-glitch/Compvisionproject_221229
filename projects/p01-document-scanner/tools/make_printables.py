"""Generate a printable A4 sheet of MOCK ID cards for the capture checklist.

    python -m tools.make_printables

The cards are clearly marked as specimens and carry invented data, so real
identity documents never need to be photographed or committed. They are
drawn at the true ISO/IEC 7810 ID-1 size (85.6 x 53.98 mm) when printed at
100% scale; the 100 mm bar on the sheet lets you check the printer did not
rescale the page.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DPI = 300
MM = DPI / 25.4
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "printables"

CARDS = [
    {"name": "Sample Student One", "number": "MOCK-0001", "dept": "Computer Engineering", "color": (30, 90, 160)},
    {"name": "Sample Student Two", "number": "MOCK-0002", "dept": "Mechatronics", "color": (150, 40, 50)},
    {"name": "Sample Visitor", "number": "MOCK-0003", "dept": "Guest Pass", "color": (40, 120, 70)},
    {"name": "Sample Staff Member", "number": "MOCK-0004", "dept": "Laboratory Staff", "color": (110, 70, 140)},
]


def font(size_mm: float):
    return ImageFont.load_default(size=int(size_mm * MM))


def draw_card(info: dict) -> Image.Image:
    w, h = round(85.6 * MM), round(53.98 * MM)
    card = Image.new("RGB", (w, h), (248, 246, 240))
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, w, round(11 * MM)), fill=info["color"])
    draw.text((round(4 * MM), round(2.5 * MM)), "STUDENT CARD  -  SPECIMEN", fill="white", font=font(4.2))
    # Portrait placeholder (a silhouette, not a face).
    px, py = round(4 * MM), round(15 * MM)
    draw.rectangle((px, py, px + round(22 * MM), py + round(28 * MM)), fill=(205, 210, 215))
    draw.ellipse((px + round(6 * MM), py + round(4 * MM), px + round(16 * MM), py + round(14 * MM)), fill=(150, 155, 165))
    draw.rectangle((px + round(3 * MM), py + round(16 * MM), px + round(19 * MM), py + round(28 * MM)), fill=(150, 155, 165))
    x = round(30 * MM)
    rows = [("Name", info["name"]), ("No.", info["number"]), ("Dept.", info["dept"]), ("Valid", "NOT A VALID DOCUMENT")]
    for i, (label, value) in enumerate(rows):
        y = round((16 + i * 7.5) * MM)
        draw.text((x, y), label, fill=(110, 110, 110), font=font(2.6))
        draw.text((x, y + round(2.8 * MM)), value, fill=(20, 20, 20), font=font(3.4))
    # Barcode-like stripes: fine detail that shows blur and warp quality.
    bx, by = round(30 * MM), round(46 * MM)
    for i in range(60):
        if (i * 7919) % 5 < 3:
            draw.rectangle((bx + i * round(0.8 * MM), by, bx + i * round(0.8 * MM) + round(0.4 * MM), by + round(5 * MM)), fill="black")
    draw.rectangle((0, 0, w - 1, h - 1), outline=(120, 120, 120), width=2)
    return card


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (round(210 * MM), round(297 * MM)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((round(15 * MM), round(12 * MM)), "P01 / P09 mock ID cards - print at 100% (no 'fit to page')",
              fill="black", font=font(4.5))
    draw.text((round(15 * MM), round(19 * MM)), "Invented data. Specimens only. Cut along the grey border.",
              fill=(90, 90, 90), font=font(3.5))
    for i, info in enumerate(CARDS):
        col, row = i % 2, i // 2
        sheet.paste(draw_card(info), (round((15 + col * 95) * MM), round((32 + row * 65) * MM)))
    # 100 mm check bar with 10 mm ticks.
    y = round(170 * MM)
    x0 = round(15 * MM)
    draw.rectangle((x0, y, x0 + round(100 * MM), y + round(2 * MM)), fill="black")
    for tick in range(11):
        tx = x0 + round(tick * 10 * MM)
        draw.rectangle((tx, y - round(3 * MM), tx + 3, y), fill="black")
    draw.text((x0, y + round(4 * MM)), "This bar must measure exactly 100 mm on paper.", fill="black", font=font(3.5))

    pdf_path = OUT_DIR / "mock_id_cards_A4.pdf"
    sheet.save(pdf_path, "PDF", resolution=DPI)
    draw_card(CARDS[0]).save(OUT_DIR / "mock_id_card_preview.png")
    print("wrote", pdf_path)


if __name__ == "__main__":
    main()
