import csv

import numpy as np
import pytest

from sketch_vision import clean


def test_every_mistake_is_reported_once_and_good_photos_stay(folder, make_scene, colour_embed):
    leak = np.asarray(make_scene(202, (60, 60, 220)))[None]
    report = clean.clean(folder, leak, colour_embed)
    assert {r["file"]: r["reason"] for r in report} == {
        "blue/94-broken.jpg": "unreadable", "red/92-blurred.png": "spoiled", "blue/93-leak.jpg": "in the test set",
        "blue/95-leak-again.jpg": "in the test set",
        "red/90-copy.jpg": "copy", "red/91-wrong.jpg": "wrong label"}
    assert len(report) == 6
    detail = {r["file"]: r["detail"] for r in report}
    assert detail["red/90-copy.jpg"] == "same picture as red/03.jpg"
    assert detail["red/91-wrong.jpg"].startswith("looks like blue")


def test_nothing_is_deleted(folder, colour_embed):
    before = sorted(folder.rglob("*"))
    clean.clean(folder, embed=colour_embed)
    assert sorted(folder.rglob("*")) == before


def test_the_report_opens_as_a_spreadsheet(tmp_path):
    rows = [{"file": "a, b/1.jpg", "reason": "copy", "detail": "same picture as x"}]
    clean.write(rows, tmp_path / "out" / "report.csv")
    assert list(csv.DictReader((tmp_path / "out" / "report.csv").open())) == rows


def test_an_empty_folder_gets_a_helpful_message(tmp_path):
    with pytest.raises(ValueError, match="one sub-folder per label"):
        clean.clean(tmp_path)
