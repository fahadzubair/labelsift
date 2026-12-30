"""Splits EuroSAT (27,000 labelled satellite photos, MIT licence) into groups.

Four groups that never share a photo: a practice collection for choosing the
settings, a final collection for the reported results, and a test set for each.
"""
import io
import random
import zipfile
from pathlib import Path

from PIL import Image

from .fetch import ROOT, need

DATA = ROOT / "data"
PER_CLASS = {"practice": 500, "practice_test": 200, "final": 500, "final_test": 300}


def split(names: list[str], per_class=PER_CLASS, seed=0) -> dict[str, list[tuple[str, str]]]:
    """Returns {group: [(file name, class)]}. The same seed always gives the same split."""
    by_class: dict[str, list[str]] = {}
    for name in sorted(names):
        by_class.setdefault(Path(name).parent.name, []).append(name)
    groups = {g: [] for g in per_class}
    for label, files in sorted(by_class.items()):
        if len(files) < sum(per_class.values()):
            raise ValueError(f"Not enough photos of {label}")
        random.Random(f"{seed}-{label}").shuffle(files)
        for group, n in per_class.items():
            groups[group] += [(f, label) for f in files[:n]]
            files = files[n:]
    return groups


def load(groups=PER_CLASS):
    """Returns {group: [(photo, class)]} for the groups asked for."""
    with zipfile.ZipFile(need("data/EuroSAT_RGB.zip")) as z:
        chosen = split([n for n in z.namelist() if n.endswith(".jpg")])
        return {g: [(Image.open(io.BytesIO(z.read(f))).convert("RGB"), label) for f, label in chosen[g]] for g in groups}
