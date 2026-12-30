import hashlib
import re

import pytest

from sketch_vision import fetch


@pytest.fixture
def packing_list(tmp_path, monkeypatch):
    source = tmp_path / "source.bin"
    source.write_bytes(b"model")
    files = {"models/a.bin": (source.as_uri(), hashlib.sha256(b"model").hexdigest()), "models/b.bin": (source.as_uri(), "0" * 64)}
    monkeypatch.setattr(fetch, "FILES", files)
    return tmp_path / "root"


def test_a_file_is_fetched_once_and_checked(packing_list, monkeypatch):
    assert fetch.fetch("models/a.bin", packing_list).startswith("fetched")
    assert fetch.need("models/a.bin", packing_list).read_bytes() == b"model"
    monkeypatch.setattr(fetch.urllib.request, "urlretrieve", lambda *a: pytest.fail("Downloaded again"))
    assert fetch.fetch("models/a.bin", packing_list).startswith("already here")


def test_a_changed_file_is_refused_and_not_left_behind(packing_list):
    with pytest.raises(ValueError, match="not the file we expected"):
        fetch.fetch("models/b.bin", packing_list)
    assert not list((packing_list / "models").iterdir())


def test_a_missing_file_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m sketch_vision.fetch"):
        fetch.need("models/owl/model.safetensors", tmp_path)


def test_every_file_is_pinned():
    for name, (url, expected) in fetch.FILES.items():
        assert url.startswith("https://") and re.fullmatch("[0-9a-f]{64}", expected), name
        assert "/resolve/main/" not in url, name
