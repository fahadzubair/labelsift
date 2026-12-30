import cv2
import numpy as np
import pytest

from sketch_vision import extract, sketches, videos

BOX = [np.array([[0, 0], [1, 0], [1, 1]], float), np.array([[1, 1], [0, 1], [0, 0]], float)]
SVG = '<svg><path id="0" d="M10 10 L30 10 "/><path id="1" d="M30 10 C30 10 30 50 10 50 "/></svg>'


@pytest.fixture
def filmed(tmp_path):
    lesson = videos.Lesson("crab/0000.mp4", "crab", "crab", 0, "seed")
    return tmp_path, videos.film(lesson, BOX, np.full((90, 120, 3), 90, np.uint8), tmp_path)


def test_a_drawing_keeps_its_strokes_order_and_shape():
    first, second = sketches.strokes(SVG)
    assert first.tolist() == [[0.25, 0], [0.75, 0]]
    assert second[0].tolist() == [0.75, 0] and second[-1].tolist() == [0.25, 1]
    assert len(second) > 5  # The curve is followed, not cut short
    both = np.concatenate([first, second])
    assert both.min() >= 0 and both.max() <= 1


def test_the_answer_key_matches_what_was_filmed(filmed):
    folder, seconds = filmed
    frames = extract.read(folder / "videos" / "crab" / "0000.mp4")
    assert len(frames) == len(seconds) == videos.TITLE + videos.DRAWING + videos.FINISHED + videos.GOODBYE
    shows = [s["shows"] for s in seconds]
    assert shows[2] == "empty page" and shows[-3] == "finished" and shows[-1] == "text"
    empty, done = (cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(int) for i in (2, 11))
    y, x = np.nonzero(abs(empty - done) > 40)
    assert np.allclose([x.min(), y.min(), x.max(), y.max()], seconds[11]["box"], atol=5)


def test_the_drawing_grows(filmed):
    done = [s["done"] for s in filmed[1][2:12]]
    assert done == sorted(done) and done[0] == 0 and done[-1] == 1


def test_some_videos_are_filed_under_the_wrong_subject():
    chosen = {s: list(range(50)) for s in ("ant", "crab", "pizza")}
    lessons = videos.plan("x", chosen)
    wrong = [v for v in lessons if v.label != v.truth]
    assert 5 <= len(wrong) <= 28
    assert len({v.file for v in lessons}) == 150
    assert all(v.file.startswith(v.label + "/") for v in lessons)
    assert lessons == videos.plan("x", chosen)
