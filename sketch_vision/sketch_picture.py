"""Draws the README picture from the final run: what was found, and what the model learned.

    python -m sketch_vision.sketch_picture
"""
import csv
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import extract, sketches, tune
from .data import DATA
from .experiment import RESULTS
from .sketch_experiment import NAMES, TEST, drawn

ACROSS, WIDE, GAP = 5, 250, 16
FRAME = WIDE * 3 // 4
INK, SOFT, GOOD, BAD = "#1f2328", "#59636e", "#1a7f37", "#c0362c"
SEED = 5


def draw(out=RESULTS.parent / "docs" / "sketches.png"):
    folder, pick = DATA / "sketch-final", random.Random(SEED)
    rows = [r for r in csv.DictReader((RESULTS / "sketch-final-report.csv").open()) if r["result"] == "kept"]
    page = Image.new("RGB", (GAP + ACROSS * (WIDE + GAP), 3 * 46 + FRAME + 2 * WIDE + 90), "white")
    pen, title, text = ImageDraw.Draw(page), ImageFont.load_default(21), ImageFont.load_default(17)

    def across(y, words):
        pen.text((GAP, y + 12), words, INK, title)
        return y + 46

    top = across(0, "1.  OWL and CLIP find the finished drawing in the video")
    middle = across(top + FRAME, "2.  It is cleaned up and saved with its label")
    bottom = across(middle + WIDE, "3.  The fine-tuned model names drawings it has never seen")
    for i, subject in enumerate(pick.sample(NAMES, ACROSS)):
        x = GAP + i * (WIDE + GAP)
        row = pick.choice([r for r in rows if r["video"].startswith(subject + "/")])
        seconds, frames, _ = extract.read(folder / "videos" / row["video"])
        frame = frames[seconds.index(float(row["second"]))]
        small, scale = Image.fromarray(frame).resize((WIDE, FRAME), Image.LANCZOS), WIDE / frame.shape[1]
        ImageDraw.Draw(small).rectangle([int(row[c]) * scale for c in extract.FIELDS[4:]], outline=(26, 160, 70), width=4)
        page.paste(small, (x, top))
        box = np.array([int(row[c]) for c in extract.FIELDS[4:]])
        page.paste(Image.fromarray(extract.scan(extract.crop(frame, box))).resize((WIDE - 30, WIDE - 30), Image.LANCZOS), (x + 15, middle))
        pen.text((x + WIDE / 2, middle + WIDE - 18), subject, SOFT, text, anchor="mm")

    every = sketches.drawings()
    tests = [(s, every[s][pick.choice(TEST["final"])]) for s in pick.sample(NAMES, ACROSS)]  # Picked at random, right or wrong
    pictures = np.stack([drawn(lines) for _, lines in tests])
    before = tune.answers(tune.photo_model(), pictures, [c for _, _, c in sketches.SUBJECTS.values()])
    model = tune.new_model()
    model.load_state_dict(torch.load(folder / "model.pth", weights_only=True))
    after = tune.answers(model, pictures)
    for i, (subject, _) in enumerate(tests):
        x = GAP + i * (WIDE + GAP)
        page.paste(Image.fromarray(pictures[i]).resize((WIDE - 30, WIDE - 30), Image.LANCZOS), (x + 15, bottom))
        for line, (when, answer) in enumerate((("Before", before[i]), ("After", after[i]))):
            pen.text((x + WIDE / 2, bottom + WIDE + 4 + 26 * line), f"{when}: {NAMES[answer]}", GOOD if NAMES[answer] == subject else BAD, text, anchor="mm")
    out.parent.mkdir(exist_ok=True)
    page.save(out)


if __name__ == "__main__":
    draw()
