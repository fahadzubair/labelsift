import csv
from collections import Counter

import numpy as np
import torch

from sketch_vision import data, experiment, mess, train


def row(file, fault, source, truth="a"):
    return {"file": file, "fault": fault, "source": source, "truth": truth}


def test_the_groups_never_share_a_photo():
    names = [f"x/{c}/{i}.jpg" for c in "ab" for i in range(40)]
    sizes = {"practice": 10, "practice_test": 5, "final": 10, "final_test": 5}
    groups = data.split(names, sizes)
    files = [f for g in groups.values() for f, _ in g]
    assert len(files) == len(set(files)) == 60
    assert groups == data.split(names[::-1], sizes)


def test_the_answer_key_matches_what_was_planted(tmp_path, make_scene):
    clean = [(make_scene(i), "ab"[i % 2]) for i in range(100)]
    test = [(make_scene(1000 + i), "a") for i in range(10)]
    mess.save(mess.make(clean, test, seed=1), tmp_path)
    key = list(csv.DictReader((tmp_path / "answer_key.csv").open()))
    assert Counter(k["fault"] for k in key) == {"none": 85, "wrong_label": 15, "copy": 8, "test_copy": 4, "spoiled": 6, "unreadable": 1}
    for k in key:
        assert (tmp_path / "photos" / k["file"]).exists()
        assert (k["file"].split("/")[0] != k["truth"]) == (k["fault"] == "wrong_label")


def test_removing_either_twin_counts_as_finding_the_copy():
    key = [row("1", "none", "c1"), row("2", "copy", "c1"), row("3", "none", "c3")]
    for gone in ("1", "2"):
        s = experiment.score(key, [{"file": gone}])
        assert s["found"]["copy"]["found"] == 1 and s["good_photos_lost"] == 0
    assert experiment.score(key, [])["found"]["copy"]["found"] == 0


def test_removing_both_twins_or_a_good_photo_counts_as_a_loss():
    key = [row("1", "none", "c1"), row("2", "copy", "c1"), row("3", "none", "c3")]
    assert experiment.score(key, [{"file": "1"}, {"file": "2"}])["good_photos_lost"] == 1
    assert experiment.score(key, [{"file": "3"}])["good_photos_lost"] == 1


def test_random_removal_takes_as_many_photos_as_cleaning():
    key = [row(str(i), "none" if i > 2 else "spoiled", f"c{i}") for i in range(20)] + [row("x", "unreadable", "c5")]
    v = experiment.versions(key, [{"file": "0"}, {"file": "7"}, {"file": "x"}], seed=0)
    assert len(v["messy"]) == 20 and len(v["random"]) == len(v["cleaned"]) == 18
    assert "x" not in v["messy"] and v["random"] != v["cleaned"] and len(v["perfect"]) == 17


def test_training_learns():
    r = np.random.default_rng(0)
    y = np.arange(80) % 2
    photos = (r.integers(0, 60, (80, 16, 16, 3)) + y[:, None, None, None] * 150).astype(np.uint8)

    def small():
        torch.manual_seed(1)
        return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16 * 16 * 3, 2))
    model = train.fine_tune(photos, y, 2, seed=0, steps=40, model=small())
    assert train.accuracy(model, photos, y) > 0.95
