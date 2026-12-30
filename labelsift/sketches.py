"""Loads the openly licensed drawings and photos the videos are made from.

A drawing is kept as pen strokes, in the order they were drawn, so that a video
can show it appearing on the page.
"""
import io
import re
import tarfile
import zipfile
from collections import Counter
from functools import cache

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .fetch import SOURCES

DRAWINGS = ("train-00000-of-00001-2105d48cd919977d.parquet", "test-00000-of-00001-b19696ebe284f686.parquet")

# Each subject: its number in TU-Berlin, its folder in Caltech-101, and the ImageNet classes that mean the same thing.
SUBJECTS = {
    "airplane": (0, "airplanes", (404, 895)), "ant": (3, "ant", (310,)),
    "butterfly": (35, "butterfly", (321, 322, 323, 324, 325, 326)), "camera": (41, "camera", (732, 759)),
    "crab": (60, "crab", (118, 119, 120, 121)), "crocodile": (62, "crocodile", (49, 50)),
    "elephant": (74, "elephant", (101, 385, 386)), "hedgehog": (103, "hedgehog", (334,)),
    "kangaroo": (114, "kangaroo", (104,)), "laptop": (119, "laptop", (620, 681)),
    "lobster": (124, "lobster", (122, 123)), "panda": (143, "panda", (388,)),
    "piano": (153, "grand_piano", (579, 881)), "pizza": (159, "pizza", (963,)),
    "rooster": (173, "rooster", (7,)), "sailboat": (174, "ketch", (484, 780, 914)),
    "scorpion": (180, "scorpion", (71,)), "sea turtle": (182, "hawksbill", (33, 34)),
    "strawberry": (205, "strawberry", (949,)), "umbrella": (238, "umbrella", (879,)),
}
STEPS = np.linspace(0, 1, 9)[1:, None]


def strokes(svg: str) -> list[np.ndarray]:
    """Turns an SVG drawing into pen strokes, each a list of points. The drawing fits a 1 by 1 box."""
    lines = []
    for path in re.findall(r'<path[^>]* d="([^"]*)"', svg):
        points = []
        for command, numbers in re.findall(r"([MLC])([^MLC]*)", path):
            xy = np.array(re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", numbers), float).reshape(-1, 2)
            if command != "C":
                points += list(xy)
                continue
            for a, b, c in xy.reshape(-1, 3, 2):  # Smooth curves become short straight pieces
                start = points[-1]
                points += list((1 - STEPS) ** 3 * start + 3 * (1 - STEPS) ** 2 * STEPS * a
                               + 3 * (1 - STEPS) * STEPS ** 2 * b + STEPS ** 3 * c)
        lines.append(np.array(points))
    every = np.concatenate(lines)
    low, size = every.min(0), max(np.ptp(every, 0).max(), 1e-6)
    margin = (1 - np.ptp(every, 0) / size) / 2
    return [(line - low) / size + margin for line in lines]


def drawings(folder=SOURCES) -> dict[str, list[list[np.ndarray]]]:
    """Returns {subject: its 80 drawings}."""
    number = {str(n): name for name, (n, _, _) in SUBJECTS.items()}
    found = {name: [] for name in SUBJECTS}
    for file in DRAWINGS:
        for row in pq.read_table(folder / file).to_pylist():
            if str(row["label"]) in number:
                found[number[str(row["label"])]].append(strokes(row["svg"]))
    return found


@cache
def photos(start=0, stop=30, folder=SOURCES) -> dict[str, list[Image.Image]]:
    """Returns {subject: ordinary photos of it}. The first 30 play the reference photo in a drawing lesson."""
    name_of = {f: name for name, (_, f, _) in SUBJECTS.items()}
    found, seen = {name: [] for name in SUBJECTS}, Counter()
    with zipfile.ZipFile(folder / "caltech-101.zip") as z:
        with tarfile.open(fileobj=io.BytesIO(z.read("caltech-101/101_ObjectCategories.tar.gz"))) as t:
            for file in t:
                kind = file.name.split("/")[1] if file.name.endswith(".jpg") else None
                if kind not in name_of:
                    continue
                seen[kind] += 1
                if start < seen[kind] <= stop:
                    found[name_of[kind]].append(Image.open(t.extractfile(file)).convert("RGB"))
    return found
