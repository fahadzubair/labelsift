import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from sketch_vision import checks


def stack(*photos):
    return np.stack([np.asarray(p, np.uint8) for p in photos])


def test_each_kind_of_spoiled_photo_is_named(make_scene):
    good = make_scene(1)
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    found = checks.spoiled(stack(good, ImageEnhance.Brightness(good).enhance(0.05), Image.blend(good, Image.new("RGB", (64, 64), "white"), 0.95),
                                 noise, good.filter(ImageFilter.GaussianBlur(8))))
    assert found == {1: "too dark", 2: "too bright", 3: "static", 4: "blurred"}


def test_a_calm_lake_is_not_called_blurred():
    """It has about as little detail as a blurred photo, but it has almost no contrast either."""
    water = np.full((64, 64, 3), 60, np.uint8)
    water[np.random.default_rng(0).random((64, 64)) < 0.1] = 61
    assert checks.spoiled(water[None]) == {}


@pytest.mark.parametrize("change", [
    lambda p: p, lambda p: ImageEnhance.Brightness(p).enhance(1.15), lambda p: p.crop((3, 3, 61, 61)).resize((64, 64)),
])
def test_changed_copies_are_found_and_the_first_is_kept(make_scene, change):
    photos = stack(make_scene(1), make_scene(2), change(make_scene(1)), change(make_scene(1)))
    assert checks.copies(photos, np.ones((4, 1), np.float32)) == {2: 0, 3: 0}


def test_similar_layout_with_different_content_is_not_a_copy(make_scene):
    photos = stack(make_scene(1), make_scene(1))
    assert checks.copies(photos, np.eye(2, dtype=np.float32)) == {}


def test_a_photo_from_the_test_set_is_found(make_scene):
    ours, test = stack(make_scene(1), make_scene(2)), stack(make_scene(9), make_scene(2))
    one = np.ones((2, 1), np.float32)
    assert checks.in_test_set(ours, one, test, one) == {1}


def test_wrong_labels_are_found_with_a_suggestion():
    r = np.random.default_rng(0)
    content = np.concatenate([r.normal((1, 0), 0.1, (40, 2)), r.normal((0, 1), 0.1, (40, 2))]) * 5
    labels = np.array(["river"] * 40 + ["road"] * 40)
    labels[7] = "road"
    found = checks.wrong_labels(content, labels)
    assert list(found) == [7] and found[7][0] == "river"


def test_too_few_photos_to_judge_labels_is_an_error():
    with pytest.raises(ValueError, match="at least 2 classes"):
        checks.wrong_labels(np.zeros((6, 2)), np.array(["a"] * 5 + ["b"]))
