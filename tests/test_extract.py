import csv

import cv2
import numpy as np
import pytest

from sketch_vision import extract

PAGE, DRAWING, POSTER = [20, 20, 140, 180], [40, 40, 100, 120], [200, 40, 260, 90]


def cross(frame, box, upto=1.0):
    left, top, right, bottom = box
    cv2.line(frame, (left, top), (left + int((right - left) * upto), top + int((bottom - top) * upto)), (20, 20, 20), 3)
    if upto == 1:
        cv2.line(frame, (right, top), (left, bottom), (20, 20, 20), 3)


def lesson():
    """A title, a page with a drawing that grows, a finished poster beside it, and a goodbye."""
    frames = [np.full((200, 300, 3), 250, np.uint8)]
    for upto in (0, 0.5, 0.7, 0.9, 1, 1, 1, 1):
        desk = np.full((200, 300, 3), 90, np.uint8)
        cv2.rectangle(desk, PAGE[:2], PAGE[2:], (230, 220, 200), -1)
        cv2.rectangle(desk, (190, 30), (270, 110), (255, 255, 255), -1)
        cross(desk, POSTER)
        if upto:
            cross(desk, DRAWING, upto)
        frames.append(desk)
    return frames + [np.full((200, 300, 3), 250, np.uint8)]


class FakeVision:
    """Finds both the poster and the drawing, likes the poster more, and names what it is told to."""

    def __init__(self, subjects, sees="crab"):
        self.subjects, self.sees, self.looked = subjects, sees, []

    def find(self, frames, label):
        return np.array([[POSTER, DRAWING]] * len(frames), float), np.array([[0.9, 0.4]] * len(frames))

    def look(self, crops):
        self.looked.append(crops)
        return np.array([[c.min() < 100, 0] for c in crops], float)  # Dark lines mean a drawing

    def is_sketch(self, looks):
        return looks[:, 0]

    def name(self, looks):
        return np.array([0.9 if s == self.sees else 0.1 / (len(self.subjects) - 1) for s in self.subjects])


@pytest.fixture
def folder(tmp_path):
    def save(name, frames, rate=2, each=6):
        path = tmp_path / "videos" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (300, 200))
        for frame in frames:
            for _ in range(rate * each):  # Each moment lasts 6 seconds
                out.write(frame)
        out.release()
    save("crab/a.mp4", lesson())
    save("pizza/b.mp4", lesson())
    save("pizza/c.mp4", lesson()[:1] * 3)
    (tmp_path / "videos" / "crab" / "z.mp4").write_bytes(b"damaged")
    return tmp_path


def test_only_1_frame_in_300_is_looked_at():
    frames = extract.pick_frames(count=9000, rate=30)  # A 5 minute video
    assert frames[0] == 6300 and set(np.diff(frames)) == {90}
    assert len(frames) == 9000 / 300


def test_a_very_short_video_still_gives_frames_to_choose_from():
    assert len(extract.pick_frames(count=60, rate=30)) >= extract.KEEP
    assert extract.pick_frames(count=1, rate=30) == [0]
    assert extract.pick_frames(count=0, rate=30) == []


def test_the_right_moments_are_read(folder):
    seconds, frames, before = extract.read(folder / "videos" / "crab" / "a.mp4")
    assert seconds == [42, 45, 48, 51, 54, 57]  # The last 30% of 60 seconds
    moments = {i: lesson()[i].astype(int) for i in (0, 1, 2, 8)}

    def shows(frame):
        return min(moments, key=lambda i: abs(frame - moments[i]).mean())
    assert [shows(f) for f in frames] == [8, 8, 8, 8, 0, 0]  # Finished, then the goodbye
    assert shows(before[0]) == 1 and len(before) == len(extract.BEFORE)


def test_only_what_was_drawn_during_the_scene_counts_as_growing():
    title, empty, half, *_, done, goodbye = lesson()
    grew = extract.growth([half, done, goodbye], np.array([[POSTER, DRAWING]] * 3, float), before=[title, empty])
    assert grew[:, 0].max() == 0
    assert extract.GREW < grew[0, 1] < grew[1, 1]


def test_the_finished_drawing_is_kept_and_the_poster_is_not(folder):
    report = extract.extract(folder / "videos", folder / "out", FakeVision(["crab", "pizza"]))
    kept = [r for r in report if r["result"] == "kept"]
    assert [(r["video"], r["second"], r["left"]) for r in kept] == [("crab/a.mp4", 48, 40), ("crab/a.mp4", 51, 40)]
    assert sorted(p.name for p in (folder / "out" / "crab").iterdir()) == ["a-048.00.png", "a-051.00.png"]


def test_every_video_gets_a_reason(folder):
    extract.extract(folder / "videos", folder / "out", FakeVision(["crab", "pizza"]))
    rows = list(csv.DictReader((folder / "out" / "report.csv").open()))
    assert {r["video"]: r["result"] for r in rows} == {
        "crab/a.mp4": "kept", "crab/z.mp4": "unreadable", "pizza/b.mp4": "wrong subject", "pizza/c.mp4": "no drawing"}
    assert next(r for r in rows if r["video"] == "pizza/b.mp4")["detail"].startswith("looks like crab")
    assert not (folder / "out" / "pizza").exists()


def test_clip_is_shown_squares(folder):
    vision = FakeVision(["crab", "pizza"])
    extract.extract(folder / "videos", folder / "out", vision)
    assert all(c.shape[0] == c.shape[1] for crops in vision.looked for c in crops)


def test_a_scan_is_black_lines_on_white():
    paper = np.full((60, 160, 3), (205, 185, 150), np.uint8) * np.linspace(0.6, 1, 160)[None, :, None]
    cv2.line(paper, (10, 30), (150, 30), (60, 40, 40), 3)
    scan = extract.scan(paper.astype(np.uint8))
    assert scan.shape == (160, 160, 3)
    assert scan[80, 30].max() < 60 and scan[80, 130].max() < 60
    assert scan[60, 10:150].min() > 240 and scan[5, 5].min() > 240


def test_an_empty_folder_gets_a_helpful_message(tmp_path):
    with pytest.raises(ValueError, match="one sub-folder per subject"):
        extract.extract(tmp_path, tmp_path / "out", FakeVision(["a"]))


def test_only_some_videos_can_be_looked_at(folder):
    report = extract.extract(folder / "videos", folder / "out", FakeVision(["crab", "pizza"]), one_in=2)
    assert {r["video"] for r in report} == {"crab/a.mp4", "pizza/b.mp4"}


def test_the_drawing_is_chosen_over_the_whole_sheet_and_over_what_never_grew():
    sheet, drawing, poster = 0, 1, 2
    sure, sketch = np.array([[0.5, 0.3, 0.9]] * 3), np.array([[0.9, 0.8, 1.0]] * 3)
    grew = np.array([[0.05, 0.2, 0.0], [0.05, 0.2, 0.0], [0.01, 0.01, 0.0]])
    assert extract.choose(sure, sketch, grew) == [(0, drawing), (1, drawing)]  # Nothing grew in the last frame
