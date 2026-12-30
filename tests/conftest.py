import numpy as np
import pytest
from PIL import Image, ImageFilter


def scene(seed, colour=(120, 120, 120)):
    """A made-up photo: soft shapes with some fine texture, different for each seed."""
    r = np.random.default_rng(seed)
    small = Image.fromarray(r.integers(0, 255, (8, 8, 3), np.uint8)).resize((64, 64), Image.BICUBIC)
    x = np.asarray(small, float) * 0.4 + np.array(colour) * 0.6 + r.normal(0, 6, (64, 64, 3))
    return Image.fromarray(x.clip(0, 255).astype(np.uint8))


@pytest.fixture
def make_scene():
    return scene


@pytest.fixture
def colour_embed():
    """Stands in for the real model: describes a photo by its average colour."""
    def embed(photos):
        x = np.asarray(photos, np.float32).reshape(len(photos), -1, 3).mean(1) - 128
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    return embed


@pytest.fixture
def folder(tmp_path):
    """Two classes, 20 good photos each, plus one of every kind of mistake."""
    def save(image, name):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        image.save(path, quality=95)
    red, blue = (220, 60, 60), (60, 60, 220)
    for i in range(20):
        save(scene(i, red), f"red/{i:02}.jpg")
        save(scene(100 + i, blue), f"blue/{i:02}.jpg")
    save(scene(3, red).point(lambda v: v * 0.9), "red/90-copy.jpg")
    save(scene(200, blue), "red/91-wrong.jpg")
    save(scene(201, red).filter(ImageFilter.GaussianBlur(4)), "red/92-blurred.png")
    save(scene(202, blue), "blue/93-leak.jpg")
    save(scene(202, blue), "blue/95-leak-again.jpg")  # Also a copy, but one reason is enough
    (tmp_path / "blue" / "94-broken.jpg").write_bytes(b"\xff\xd8\xff damaged")
    (tmp_path / "blue" / "notes.txt").write_text("not a photo")
    return tmp_path
