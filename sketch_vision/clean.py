"""Checks a folder of photos sorted into one sub-folder per label.

    python -m sketch_vision.clean my-photos report.csv

Nothing is deleted. The report lists each photo to remove, why, and what to
look at, so a person can disagree.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from . import checks

SIZE = 64
TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def read(folder: Path):
    """Returns the files that open, their pixels, and the files that don't open."""
    files, photos, broken = [], [], []
    for path in sorted(p for p in folder.glob("*/*") if p.suffix.lower() in TYPES):
        try:
            with Image.open(path) as image:
                photos.append(np.asarray(image.convert("RGB").resize((SIZE, SIZE)), np.uint8))
            files.append(path.relative_to(folder).as_posix())
        except (OSError, SyntaxError, Image.DecompressionBombError):
            broken.append(path.relative_to(folder).as_posix())
    if not files:
        raise ValueError(f"No photos in {folder}. Put them in one sub-folder per label.")
    return files, np.stack(photos), broken


def clean(folder: Path, test_photos=None, embed=None) -> list[dict]:
    """Runs the checks in order, so each one works on what the last one left."""
    if embed is None:
        from .embed import embed
    files, photos, broken = read(folder)
    report = [{"file": f, "reason": "unreadable", "detail": "the file does not open"} for f in broken]
    keep = np.arange(len(files))

    def remove(found, reason, detail):
        nonlocal keep
        report.extend({"file": files[keep[i]], "reason": reason, "detail": detail(i)} for i in sorted(found))
        keep = np.delete(keep, sorted(found))

    bad = checks.spoiled(photos)
    remove(bad, "spoiled", lambda i: bad[i])
    content = np.zeros((len(files), 0), np.float32)
    if len(keep):
        vectors = embed(photos[keep])
        content = np.zeros((len(files), vectors.shape[1]), np.float32)
        content[keep] = vectors
    if test_photos is not None:
        leaked = checks.in_test_set(photos[keep], content[keep], test_photos, embed(test_photos))
        remove(leaked, "in the test set", lambda i: "the same picture is used to test the model")
    twins = checks.copies(photos[keep], content[keep])
    originals = {i: files[keep[k]] for i, k in twins.items()}
    remove(twins, "copy", lambda i: f"same picture as {originals[i]}")
    labels = np.array([files[i].split("/")[0] for i in keep])
    wrong = checks.wrong_labels(content[keep], labels)
    remove(wrong, "wrong label", lambda i: f"looks like {wrong[i][0]} (disagreement {wrong[i][1]:.2f} out of 1)")
    return report


def write(report, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, ["file", "reason", "detail"], lineterminator="\n")
        out.writeheader()
        out.writerows(report)


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description="Find photos that would harm a training set")
    ask.add_argument("folder", type=Path)
    ask.add_argument("report", type=Path)
    given = ask.parse_args()
    found = clean(given.folder)
    write(found, given.report)
    print(f"{len(found)} photos to look at. See {given.report}")
