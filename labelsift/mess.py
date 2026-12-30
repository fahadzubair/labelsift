"""Turns a clean set of photos into a messy collection, and keeps the answer key.

Planting the mistakes ourselves is what makes the results checkable: afterwards
we know exactly which ones were found and which were missed.
"""
import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

# Extra bad photos are added as a share of the clean ones. Wrong labels replace right ones.
WRONG_LABEL, COPY, TEST_COPY, SPOILED, UNREADABLE = 0.15, 0.08, 0.04, 0.06, 0.01

# People mix up things that look alike, so half of the wrong labels use these pairs.
LOOKALIKES = {
    "AnnualCrop": "PermanentCrop", "PermanentCrop": "AnnualCrop", "Forest": "SeaLake", "SeaLake": "Forest",
    "HerbaceousVegetation": "Pasture", "Pasture": "HerbaceousVegetation", "Highway": "River", "River": "Highway",
    "Industrial": "Residential", "Residential": "Industrial",
}


@dataclass
class Item:
    image: Image.Image | None  # None means the file is damaged
    label: str
    truth: str
    fault: str
    source: str  # Photos made from the same original share this


def _slightly_changed(image, r):
    """A copy the way they turn up in practice: cropped a little, brighter or darker."""
    w, h = image.size
    cut = r.randint(0, 3)
    image = image.crop((cut, cut, w - cut, h - cut)).resize((w, h))
    return ImageEnhance.Brightness(image).enhance(r.uniform(0.85, 1.15))


def _spoil(image, r):
    kind = r.choice(["blurred", "dark", "bright", "static"])
    if kind == "blurred":
        return image.filter(ImageFilter.GaussianBlur(r.uniform(4, 7)))
    if kind == "dark":
        return ImageEnhance.Brightness(image).enhance(r.uniform(0, 0.12))
    if kind == "bright":
        return Image.blend(image, Image.new("RGB", image.size, "white"), r.uniform(0.92, 1))
    noise = Image.frombytes("RGB", image.size, r.randbytes(image.width * image.height * 3))
    return Image.blend(image, noise, r.uniform(0.8, 1))


def make(clean, test, seed) -> list[Item]:
    r = random.Random(seed)
    labels = sorted({label for _, label in clean})
    items = [Item(image, label, label, "none", f"c{n}") for n, (image, label) in enumerate(clean)]
    for item in r.sample(items, int(len(clean) * WRONG_LABEL)):
        other = LOOKALIKES.get(item.truth) if r.random() < 0.5 else None
        item.label = other if other in labels else r.choice([l for l in labels if l != item.truth])
        item.fault = "wrong_label"
    good = [i for i in items if i.fault == "none"]
    extra = [Item(_slightly_changed(i.image, r), i.label, i.truth, "copy", i.source) for i in r.sample(good, int(len(clean) * COPY))]
    extra += [Item(_slightly_changed(im, r), l, l, "test_copy", f"t{n}")
              for n, (im, l) in r.sample(list(enumerate(test)), min(len(test), int(len(clean) * TEST_COPY)))]
    extra += [Item(_spoil(i.image, r), i.label, i.truth, "spoiled", i.source) for i in r.sample(good, int(len(clean) * SPOILED))]
    extra += [Item(None, i.label, i.truth, "unreadable", i.source) for i in r.sample(good, int(len(clean) * UNREADABLE))]
    items += extra
    r.shuffle(items)
    return items


def save(items, folder: Path):
    """Writes photos to folder/photos/<label>/ and the answers to a file the checks never open."""
    shutil.rmtree(folder / "photos", ignore_errors=True)
    rows = []
    for n, item in enumerate(items):
        path = folder / "photos" / item.label / f"{n:05}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        if item.image is None:
            path.write_bytes(b"\xff\xd8\xff damaged")
        else:
            item.image.save(path, quality=90)
        rows.append([str(path.relative_to(folder / "photos")), item.fault, item.truth, item.source])
    with (folder / "answer_key.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["file", "fault", "truth", "source"], *rows])
