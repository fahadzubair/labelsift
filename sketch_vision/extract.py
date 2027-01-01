"""Turns a folder of drawing videos into labelled sketches.

    python -m sketch_vision.extract my-videos my-sketches

my-videos has one sub-folder per subject, for example my-videos/crab/lesson.mp4.
Scanning every frame of every video would take days. A lesson ends with the
finished drawing, so only the last 30% of each video is looked at, one frame
every 3 seconds. At 30 frames a second that is 1 frame in 300.

For each frame: OWL suggests where the drawing is, CLIP says which suggestion is
a drawing and of what, and the video itself shows whether it grew on the page.
report.csv explains every video, including the ones with nothing worth keeping.

The numbers below were chosen on the practice videos only.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SKIP = 0.7  # Share of the video to skip. The drawing isn't finished yet
EVERY = 3  # Seconds between frames. Neighbouring frames show the same thing
BEFORE = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # Where to peek at the page before it was finished. No model looks at these
NEW_SCENE = 0.25  # Share of the picture that changes when the video cuts to something else
CHANGED = 25  # Difference in brightness, from 0 to 255, that counts as a change
GREW = 0.02  # Share of a box that must have changed while drawing
IS_SKETCH = 0.3
KEEP = 2  # Frames per video. The last ones, because lessons end with the finished drawing
LABEL_GAP = 0.4
EDGE = 6
FIELDS = ["video", "result", "detail", "second", "left", "top", "right", "bottom"]


def pick_frames(count: int, rate: float, skip=SKIP, every=EVERY) -> list[int]:
    """Which frames of a video to look at. A very short video still gives enough frames to choose from."""
    start = min(round(count * skip), max(count - KEEP, 0))
    step = max(1, min(round(rate * every), (count - start) // KEEP))
    return list(range(start, count, step))


def read(path: Path, skip=SKIP, every=EVERY):
    """Returns the seconds looked at, those frames, and a few earlier frames to compare them with.

    It jumps straight to each frame instead of reading the whole video.
    """
    video = cv2.VideoCapture(str(path))
    try:
        rate, count = video.get(cv2.CAP_PROP_FPS) or 30, int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        def at(numbers):
            for n in numbers:
                video.set(cv2.CAP_PROP_POS_FRAMES, n)
                good, frame = video.read()
                if good:
                    yield n, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        before = [frame for _, frame in at(int(count * share) for share in BEFORE)]
        looked = list(at(pick_frames(count, rate, skip, every)))
        return [round(n / rate, 2) for n, _ in looked], [frame for _, frame in looked], before
    finally:
        video.release()


def growth(frames, boxes, before) -> np.ndarray:
    """How much of each box changed since we first saw its scene.

    A photo lying next to the page can look just like a drawing. But it is there
    from the start and never changes, and a drawing appears while we watch.
    """
    grey = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(int) for f in [*before, *frames]]
    grew = np.zeros(boxes.shape[:2])
    for i, now in enumerate(grey[len(before):]):
        for earlier in grey[:len(before) + i]:
            changed = abs(now - earlier) > CHANGED
            if changed.mean() <= NEW_SCENE:  # The same scene, not the title or the goodbye
                for j, (left, top, right, bottom) in enumerate(boxes[i].astype(int)):
                    grew[i, j] = changed[top:bottom + 1, left:right + 1].mean()
                break
    return grew


def crop(frame, box):
    left, top, right, bottom = box.astype(int)
    return frame[max(top - EDGE, 0):bottom + EDGE, max(left - EDGE, 0):right + EDGE]


def square(picture):
    """Adds paper around the picture. CLIP trims pictures to a square, which would cut off a crocodile's head and tail."""
    h, w = picture.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    paper = np.median(picture.reshape(-1, 3), 0).tolist()
    return cv2.copyMakeBorder(picture, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=paper)


def scan(picture):
    """Black lines on white, like a scanner: takes out the colour of the paper and the shadows on it."""
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    paper = cv2.GaussianBlur(cv2.dilate(grey, np.ones((15, 15))), (0, 0), 15)
    ink = (grey / np.maximum(paper, 1)).clip(0, 1)
    dark = np.percentile(ink, 1)
    ink = ((ink - dark) / (1 - dark + 1e-6) * 1.08).clip(0, 1)
    return square(np.repeat((ink * 255).astype(np.uint8)[..., None], 3, 2))


def suggest(frames, label, vision):
    """OWL's boxes in every frame, how sure it is of each, and how much CLIP thinks each is a drawing."""
    boxes, sure = vision.find(frames, label)
    looks = vision.look([square(crop(f, b)) for f, some in zip(frames, boxes) for b in some])
    return boxes, sure, vision.is_sketch(looks).reshape(sure.shape)


def choose(sure, sketch, grew) -> list[tuple[int, int]]:
    """Returns [(which frame, which box)] for the frames worth keeping.

    A box around the whole sheet of paper also holds the drawing, but most of it
    is empty. So a box scores higher when more of it was drawn on.
    """
    sketch = sketch * (grew >= GREW)
    best = (sketch * grew * np.sqrt(sure)).argmax(1)
    return [(i, int(b)) for i, b in enumerate(best) if sketch[i, b] > IS_SKETCH][-KEEP:]


def extract(folder: Path, out: Path, vision=None, skip=SKIP, every=EVERY, one_in=1) -> list[dict]:
    videos = sorted(p for p in folder.glob("*/*") if p.suffix.lower() in TYPES)[::one_in]
    if not videos:
        raise ValueError(f"No videos in {folder}. Put them in one sub-folder per subject.")
    if vision is None:
        from .vision import Vision
        vision = Vision(sorted({v.parent.name for v in videos}))
    subjects = vision.subjects
    report = []
    for video in videos:
        label, name = video.parent.name, video.relative_to(folder).as_posix()
        seconds, frames, before = read(video, skip, every)
        if not frames:
            report.append({"video": name, "result": "unreadable", "detail": "the file does not open"})
            continue
        boxes, sure, sketch = suggest(frames, label, vision)
        found = choose(sure, sketch, growth(frames, boxes, before))
        if not found:
            report.append({"video": name, "result": "no drawing", "detail": "nothing that looks like a drawing grew on the page"})
            continue
        scans = [scan(crop(frames[i], boxes[i, b])) for i, b in found]
        fit = vision.name(vision.look(scans))
        gap = fit.max() - fit[subjects.index(label)]
        wrong = gap > LABEL_GAP
        detail = f"looks like {subjects[fit.argmax()]} (disagreement {gap:.2f} out of 1)" if wrong else ""
        for (i, b), picture in zip(found, scans):
            report.append({"video": name, "result": "wrong subject" if wrong else "kept", "detail": detail, "second": seconds[i],
                           **dict(zip(FIELDS[4:], (int(v) for v in boxes[i, b])))})
            if not wrong:
                path = out / label / f"{video.stem}-{seconds[i]:06.2f}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(picture).save(path)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "report.csv").open("w", newline="") as f:
        rows = csv.DictWriter(f, FIELDS, lineterminator="\n")
        rows.writeheader()
        rows.writerows(report)
    return report


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description="Turn drawing videos into labelled sketches")
    ask.add_argument("videos", type=Path)
    ask.add_argument("sketches", type=Path)
    given = ask.parse_args()
    done = extract(given.videos, given.sketches)
    kept = sum(r["result"] == "kept" for r in done)
    print(f"{kept} sketches kept from {len({r['video'] for r in done})} videos. See {given.sketches / 'report.csv'}")
