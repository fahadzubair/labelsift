"""Draws examples of what was removed from the final collection, and why.

    python -m sketch_vision.picture
"""
import csv
import random

from PIL import Image, ImageDraw, ImageFont

from .data import DATA
from .experiment import RESULTS

ROWS = [("spoiled", "Spoiled"), ("copy", "Copies"), ("wrong label", "Wrong labels")]
SIDE, GAP, LEFT, TEXT, ACROSS = 128, 14, 150, 44, 6


def spaced(name):
    words = "".join(f" {c}" if c.isupper() and i else c for i, c in enumerate(name))
    return words if len(words) <= 14 else words.split()[0]


def draw(out=RESULTS.parent / "docs" / "found.png"):
    report = list(csv.DictReader((RESULTS / "final-report.csv").open()))
    photos = DATA / "final" / "photos"
    page = Image.new("RGB", (LEFT + ACROSS * (SIDE + GAP), len(ROWS) * (SIDE + TEXT + GAP) + GAP), "white")
    pen, big, small = ImageDraw.Draw(page), ImageFont.load_default(20), ImageFont.load_default(13)

    def put(file, column, y, lines):
        x = LEFT + column * (SIDE + GAP)
        page.paste(Image.open(photos / file).convert("RGB").resize((SIDE, SIDE), Image.LANCZOS), (x, y))
        pen.multiline_text((x, y + SIDE + 4), "\n".join(lines), "#333333", small)

    for n, (reason, title) in enumerate(ROWS):
        y = GAP + n * (SIDE + TEXT + GAP)
        pen.text((GAP, y + SIDE // 2 - 12), title, "#111111", big)
        some = random.Random(4).sample([r for r in report if r["reason"] == reason], ACROSS)
        if reason == "copy":  # Shown in pairs: the photo that was kept, then its copy
            for i, r in enumerate(some[: ACROSS // 2]):
                put(r["detail"].removeprefix("same picture as "), 2 * i, y, ["Kept"])
                put(r["file"], 2 * i + 1, y, ["Its copy, removed"])
            continue
        for i, r in enumerate(some):
            label = spaced(r["file"].split("/")[0])
            if reason == "spoiled":
                put(r["file"], i, y, [r["detail"].capitalize()])
            else:
                guess = spaced(r["detail"].removeprefix("looks like ").split(" (")[0])
                put(r["file"], i, y, [f"Label: {label}", f"Looks: {guess}"])
    out.parent.mkdir(exist_ok=True)
    page.save(out)


if __name__ == "__main__":
    draw()
