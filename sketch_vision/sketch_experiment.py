"""Films lessons, extracts the sketches, fine-tunes on them, and measures both steps.

    python -m sketch_vision.sketch_experiment             the reported results
    python -m sketch_vision.sketch_experiment --practice  the videos the settings were chosen on
    add --reuse to only repeat the fine-tuning, on the sketches found last time

The model is tested on drawings that were never filmed, on ordinary photos to see
what it forgot, and on ImageNet-Sketch, which other researchers collected.
"""
import argparse
import io
import json
import statistics
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from . import extract, sketches, tune, videos
from .data import DATA
from .experiment import RESULTS
from .fetch import need
from .vision import Vision

NAMES = list(sketches.SUBJECTS)
FILM = {"practice": range(0, 5), "final": range(20, 50)}  # Which of the 80 drawings of each subject
TEST = {"practice": range(5, 20), "final": range(50, 80)}
DONE, OVERLAP = 0.95, 0.5  # A good crop shows a finished drawing, and its box matches the real one
BRIGHT = 150


def overlap(a, b) -> float:
    """1 when two boxes are the same, 0 when they don't touch."""
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(wide, 0) * max(high, 0)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def score(key: dict, report: list[dict]) -> dict:
    """Compares the extraction report with the answer key."""
    shows = {(f["file"], f["second"]): f for f in key["frames"]}
    wrong = {v["file"] for v in key["videos"] if v["label"] != v["truth"]}

    def good(row):
        frame = shows[row["video"], int(row["second"])]
        return bool(frame["box"]) and frame["done"] >= DONE and overlap([row[c] for c in extract.FIELDS[4:]], frame["box"]) > OVERLAP

    kept = [r for r in report if r["result"] == "kept"]
    flagged = {r["video"] for r in report if r["result"] == "wrong subject"}
    return {
        "videos": len(key["videos"]),
        "kept": len(kept), "kept_good_crop": sum(good(r) for r in kept),
        "kept_good_crop_and_right_subject": sum(good(r) and r["video"] not in wrong for r in kept),
        "videos_kept": len({r["video"] for r in kept}),
        "wrong_subject_videos": len(wrong), "wrong_subject_videos_caught": len(wrong & flagged),
        "right_videos_lost_as_wrong": len(flagged - wrong),
    }


def drawn(lines) -> np.ndarray:
    """A test drawing, black on white."""
    page = np.full((448, 448, 3), 255, np.uint8)
    for line in lines:
        cv2.polylines(page, [(line * 400 + 24).astype(int)], False, (0, 0, 0), 6, cv2.LINE_AA)
    return tune.fit(page)


def internet_sketches():
    pictures, y = [], []
    with zipfile.ZipFile(need("data/sources/imagenet-sketch-20.zip")) as z:
        for name in z.namelist():
            image = np.asarray(Image.open(io.BytesIO(z.read(name))).convert("RGB"))
            pictures.append(tune.fit(extract.square(image)))
            y.append(NAMES.index(name.split("/")[0]))
    return np.stack(pictures), np.array(y)


def photos(start, stop):
    chosen = [(tune.fit(extract.square(np.asarray(p))), NAMES.index(s)) for s, some in sketches.photos(start, stop).items() for p in some]
    return np.stack([p for p, _ in chosen]), np.array([y for _, y in chosen])


def bright_frames(folder: Path):
    """The simple way: keep every bright frame, because paper is white. Label it by its folder."""
    pictures, y = [], []
    for path in sorted((folder / "videos").glob("*/*.mp4")):
        for frame in extract.read(path, skip=0)[1]:
            if frame.mean() > BRIGHT:
                pictures.append(tune.fit(frame))
                y.append(NAMES.index(path.parent.name))
    return np.stack(pictures), np.array(y)


def extracted(folder: Path):
    files = sorted((folder / "sketches").glob("*/*.png"))
    return np.stack([tune.fit(np.asarray(Image.open(f))) for f in files]), np.array([NAMES.index(f.parent.name) for f in files])


def perfect(folder: Path, key: dict):
    """The best any extraction could do: the real boxes and the real subjects, from the answer key."""
    truth = {v["file"]: v["truth"] for v in key["videos"]}
    done: dict[str, list] = {}
    for f in key["frames"]:
        if f["done"] >= DONE:
            done.setdefault(f["file"], []).append(f)
    pictures, y = [], []
    for file, some in done.items():
        frames = extract.read(folder / "videos" / file, skip=0, every=1)[1]
        for f in some[-extract.KEEP:]:
            pictures.append(tune.fit(extract.scan(extract.crop(frames[f["second"]], np.array(f["box"])))))
            y.append(NAMES.index(truth[file]))
    return np.stack(pictures), np.array(y)


def frames_looked_at(folder: Path, skip=extract.SKIP, every=extract.EVERY) -> dict:
    """How many frames the models look at, compared with how many there are."""
    total = looked = 0
    for path in (folder / "videos").glob("*/*.mp4"):
        video = cv2.VideoCapture(str(path))
        count, rate = int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        video.release()
        total, looked = total + count, looked + len(extract.pick_frames(count, rate, skip, every))
    return {"frames_in_the_videos": total, "frames_looked_at": looked}


def compare_sampling(folder: Path, key: dict) -> dict:
    """Is anything lost by looking at so few frames? Times both ways on the same videos."""
    vision, found = Vision(sorted(NAMES)), {}
    for name, skip, every in (("whole_video_every_second", 0, 1), ("last_30_percent_every_3_seconds", extract.SKIP, extract.EVERY)):
        began = time.time()
        report = extract.extract(folder / "videos", folder / name, vision, skip, every)
        took = time.time() - began
        found[name] = frames_looked_at(folder, skip, every) | {"seconds": round(took, 1)} | score(key, report)
        print(name, found[name], flush=True)
    return found


def run(group: str, seeds, reuse=False):
    folder, saved = DATA / f"sketch-{group}", RESULTS / f"sketch-{group}.json"
    if reuse:
        result = {k: v for k, v in json.loads(saved.read_text()).items() if k in ("extraction", "sampling")}
    else:
        videos.make(group, {s: list(FILM[group]) for s in NAMES}, folder)
        report = extract.extract(folder / "videos", folder / "sketches")
        answers = json.loads((folder / "answer_key.json").read_text())  # Opened only now, after the extraction
        result = {"extraction": frames_looked_at(folder) | score(answers, report)}
        if group == "practice":
            result["sampling"] = compare_sampling(folder, answers)
    key = json.loads((folder / "answer_key.json").read_text())
    print(json.dumps(result, indent=1), flush=True)

    every = sketches.drawings()
    tests = {"new_drawings": (np.stack([drawn(every[s][n]) for s in NAMES for n in TEST[group]]), np.repeat(np.arange(len(NAMES)), len(TEST[group]))),
             "photos": photos(30, 45)}
    if group == "final":
        tests["imagenet_sketch"] = internet_sketches()

    def measure(model, classes=None):
        found = {}
        for name, (pictures, y) in tests.items():
            right = tune.answers(model, pictures, classes) == y
            found[name] = round(100 * float(right.mean()), 2)
            found[f"{name}_by_subject"] = {s: round(100 * float(right[y == i].mean()), 1) for i, s in enumerate(NAMES)}
        return found

    before = measure(tune.photo_model().to(tune.device()), [c for _, _, c in sketches.SUBJECTS.values()])
    result |= {"test_pictures": {n: len(y) for n, (_, y) in tests.items()}, "before_fine_tuning": before, "fine_tuned_on": {}}
    print("before", {n: before[n] for n in tests}, flush=True)
    found, old = extracted(folder), photos(0, 30)
    lessons = {"bright_frames": (bright_frames(folder), old), "extracted_without_photos": (found, None), "extracted_last_layer_only": (found, old), "extracted": (found, old), "perfect": (perfect(folder, key), old)}
    for name, ((pictures, y), keep) in lessons.items():
        runs = []
        for seed in seeds:
            model = tune.fine_tune(pictures, y, seed, keep, last_only=name.endswith("last_layer_only"))
            runs.append(measure(model))
            print(name, seed, {n: runs[-1][n] for n in tests}, flush=True)
            if name == "extracted" and seed == seeds[0]:
                torch.save(model.state_dict(), folder / "model.pth")
        result["fine_tuned_on"][name] = {"pictures": len(y)} | {
            n: {"runs": [r[n] for r in runs], "average": round(statistics.mean(r[n] for r in runs), 2),
                "by_subject": {s: round(statistics.mean(r[f"{n}_by_subject"][s] for r in runs), 1) for s in NAMES}} for n in tests}
    RESULTS.mkdir(exist_ok=True)
    saved.write_text(json.dumps(result, indent=2) + "\n")
    (RESULTS / f"sketch-{group}-report.csv").write_text((folder / "sketches" / "report.csv").read_text())


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--practice", action="store_true")
    ask.add_argument("--reuse", action="store_true")
    given = ask.parse_args()
    run("practice", range(1), given.reuse) if given.practice else run("final", range(3), given.reuse)
