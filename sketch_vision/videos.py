"""Films made-up "how to draw" lessons, and keeps an answer key.

Real lessons are mostly not drawing: a title, a photo of the real thing, an
empty page, a half-finished sketch, a goodbye screen. These videos have the same
clutter. Because we filmed them, we know what every frame shows.
"""
import json
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import sketches

WIDTH, HEIGHT, FPS = 640, 480, 30
LENGTH = (30, 60)  # Seconds
DRAWN = 3  # The pencil moves every 3rd frame, 10 times a second
WRONG_SUBJECT = 0.1  # Search results are not always what was searched for
PAPERS = [(255, 255, 255), (238, 246, 250), (225, 238, 245), (205, 215, 220), (150, 185, 205)]
INKS = [(30, 30, 30), (70, 70, 70), (95, 85, 80), (120, 60, 30), (40, 40, 130)]


@dataclass
class Lesson:
    file: str
    label: str  # What the video was found under
    truth: str  # What it really shows
    drawing: int
    seed: str


def plan(group: str, chosen: dict[str, list[int]]) -> list[Lesson]:
    r = random.Random(group)
    lessons = []
    for truth, numbers in chosen.items():
        for n in numbers:
            wrong = r.random() < WRONG_SUBJECT
            label = r.choice([s for s in chosen if s != truth]) if wrong else truth
            lessons.append(Lesson("", label, truth, n, f"{group}-{truth}-{n}"))
    r.shuffle(lessons)
    for n, lesson in enumerate(lessons):
        lesson.file = f"{lesson.label}/{n:04}.mp4"
    return lessons


def _write(frame, text, y, colour, size=1.3):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, size, 2)
    cv2.putText(frame, text, ((WIDTH - w) // 2, y), cv2.FONT_HERSHEY_DUPLEX, size, colour, 2, cv2.LINE_AA)


def _title(lesson, photo, r):
    if r.random() < 0.6:
        side = max(WIDTH / photo.shape[1], HEIGHT / photo.shape[0])
        frame = cv2.resize(photo, None, fx=side, fy=side)[:HEIGHT, :WIDTH]
        frame = cv2.copyMakeBorder(frame, 0, HEIGHT - frame.shape[0], 0, WIDTH - frame.shape[1], cv2.BORDER_REPLICATE)
        cv2.rectangle(frame, (0, 380), (WIDTH, 460), (255, 255, 255), -1)
        _write(frame, f"How to draw: {lesson.label}", 432, (40, 40, 40))
        return frame, "photo"
    frame = np.full((HEIGHT, WIDTH, 3), r.choice([(255, 255, 255), (250, 235, 215), (120, 200, 250)]), np.uint8)
    _write(frame, "How to draw", 200, (40, 40, 40), 1.8)
    _write(frame, lesson.label, 280, (40, 40, 200), 1.8)
    return frame, "text"


def _desk(r):
    colour = r.choice([(70, 110, 160), (40, 60, 90), (205, 210, 215), (235, 235, 235), (120, 130, 120)])
    noise = np.random.default_rng(r.getrandbits(32))
    grain = cv2.resize(noise.normal(0, 10, (HEIGHT // 3, 6)), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    return (np.array(colour, float) + grain[..., None]).clip(0, 255).astype(np.uint8)


def timeline(r) -> tuple[int, int, int, int]:
    """When the title ends, the drawing is finished, the goodbye starts, and the video ends. In seconds."""
    length = r.randint(*LENGTH)
    return max(2, round(length * r.uniform(0.04, 0.12))), round(length * r.uniform(0.7, 0.88)), round(length * r.uniform(0.93, 1)), length


def film(lesson: Lesson, lines, photo, folder: Path) -> list[dict]:
    """Writes one video and returns what each second of it shows."""
    r = random.Random(lesson.seed)
    beside = r.random() < 0.6  # A reference photo next to the page
    title, kind = _title(lesson, photo, r)
    start, finished, goodbye_at, length = timeline(r)
    desk = _desk(r)

    # The page: tilted a little and somewhere on the desk.
    tall = r.uniform(300, 400) if beside else r.uniform(320, 440)
    wide = tall * r.uniform(0.72, 0.95)
    x = r.uniform(wide / 2 + 10, WIDTH - 230 - wide / 2) if beside and wide < 380 else r.uniform(wide / 2 + 10, WIDTH - wide / 2 - 10)
    centre = (x, r.uniform(tall / 2 - 10, HEIGHT - tall / 2 + 10))
    tilt = r.uniform(-10, 10)
    corners = cv2.boxPoints((centre, (wide, tall), tilt))
    cv2.fillPoly(desk, [corners.astype(int)], r.choice(PAPERS), cv2.LINE_AA)
    if beside:
        w = int(min(WIDTH - (x + wide / 2) - 25, 210))
        if w > 90:
            h = int(w * photo.shape[0] / photo.shape[1])
            small = cv2.resize(photo, (w, min(h, 300)))
            top = r.randint(10, HEIGHT - small.shape[0] - 10)
            desk[top:top + small.shape[0], WIDTH - w - 8:WIDTH - 8] = small

    size = wide * r.uniform(0.6, 0.85)
    angle = np.deg2rad(tilt)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    lines = [((line - 0.5) * size) @ turn.T + centre for line in lines]
    ink, thick = r.choice(INKS), r.choice([2, 2, 3])
    total = sum(len(line) for line in lines)
    light = np.linspace(r.uniform(0.75, 1), r.uniform(0.9, 1.1), WIDTH, dtype=np.float32)[None, :, None]
    static = np.random.default_rng(r.getrandbits(32)).normal(0, 3, (4, HEIGHT, WIDTH, 3)).astype(np.float32)

    path = folder / "videos" / lesson.file
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not out.isOpened():
        raise OSError(f"Can't write {path}")
    seconds, page, drawn, everything = [], desk.copy(), 0, []
    goodbye = np.full((HEIGHT, WIDTH, 3), r.choice([(255, 255, 255), (60, 60, 220), (240, 240, 240)]), np.uint8)
    _write(goodbye, "Thanks for watching!", 220, (30, 30, 30))
    _write(goodbye, "Like and subscribe", 290, (30, 30, 30), 1)

    points = [(n, k) for n, line in enumerate(lines) for k in range(len(line))]
    # One second passes before the first line, so every lesson shows an empty page
    first_line, last_line = (start + 1) * FPS, finished * FPS
    for i in range(length * FPS):
        if i % DRAWN == 0:
            box, done = None, 0.0
            if i < start * FPS:
                frame, what = title, kind
            elif i >= goodbye_at * FPS:
                frame, what = goodbye, "text"
            else:
                upto = int(total * min(max((i - first_line) / (last_line - first_line), 0), 1))
                for n, k in points[drawn:upto]:
                    a, b = lines[n][max(k - 1, 0)], lines[n][k]
                    cv2.line(page, a.astype(int).tolist(), b.astype(int).tolist(), ink, thick, cv2.LINE_AA)
                    everything.append(b)
                drawn, frame, done = upto, page, upto / total
                if 0 < drawn < total:  # The pencil, resting on the last point
                    frame = page.copy()
                    tip = everything[-1]
                    cv2.line(frame, tip.astype(int).tolist(), (tip + (90, 120)).astype(int).tolist(), (60, 170, 230), 9, cv2.LINE_AA)
                if everything:
                    low, high = np.min(everything, 0), np.max(everything, 0)
                    box = [round(float(v), 1) for v in (*low, *high)]
                what = "empty page" if not drawn else "finished" if drawn == total else "unfinished"
            ready = (frame * light + static[i // DRAWN % len(static)]).clip(0, 255).astype(np.uint8)
        out.write(ready)
        if i % FPS == 0:
            seconds.append({"file": lesson.file, "second": len(seconds), "shows": what, "done": round(done, 2), "box": box})
    out.release()
    return seconds


def make(group: str, chosen: dict[str, list[int]], folder: Path):
    """Films a lesson for each chosen drawing. The answers go in a file the extraction never opens."""
    shutil.rmtree(folder, ignore_errors=True)
    drawings, photos = sketches.drawings(), sketches.photos()
    lessons = plan(group, chosen)
    r = random.Random(f"{group}-photos")
    half = 0 if group == "practice" else 1  # No reference photo is used in both groups
    pictures = [np.asarray(r.choice(photos[l.truth][half::2]))[..., ::-1].copy() for l in lessons]
    with ProcessPoolExecutor(6) as pool:
        filmed = pool.map(film, lessons, [drawings[l.truth][l.drawing] for l in lessons], pictures, [folder] * len(lessons), chunksize=8)
        frames = [second for video in filmed for second in video]
    (folder / "answer_key.json").write_text(json.dumps({"videos": [asdict(l) for l in lessons], "frames": frames}))
