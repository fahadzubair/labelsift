"""Nothing but fetch.py and bundle.py may use the internet."""
import re
import subprocess
import sys

import pytest

from sketch_vision import bundle
from sketch_vision.fetch import ROOT, fingerprint

LIST = """numpy==2.6.0
colorama==0.4.6 ; sys_platform == 'win32'
torch==2.16.0 ; sys_platform != 'linux'
torch==2.16.0+cpu ; sys_platform == 'linux'
"""


@pytest.fixture
def packed(tmp_path):
    out = tmp_path / "bundle"
    (out / "models").mkdir(parents=True)
    (out / "models" / "a.bin").write_bytes(b"model")
    (out / "check.py").write_text(bundle.CHECK)
    bundle.seal(out)
    return out


def check(folder):
    done = subprocess.run([sys.executable, "-I", str(folder / "check.py")], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def test_a_good_bundle_passes(packed):
    assert check(packed) == (0, "2 files, all unchanged\n")


@pytest.mark.parametrize("harm, says", [
    (lambda f: f.write_bytes(b"other"), "changed: models/a.bin"), (lambda f: f.unlink(), "missing: models/a.bin"),
    (lambda f: f.with_name("extra.py").write_text("x"), "not on the list: models/extra.py")])
def test_a_damaged_bundle_is_refused(packed, harm, says):
    harm(packed / "models" / "a.bin")
    code, message = check(packed)
    assert code == 1 and says in message


def test_libraries_are_chosen_for_the_other_computer():
    assert bundle.for_other_computer(LIST, "linux") == ["numpy==2.6.0", "torch==2.16.0+cpu"]
    assert bundle.for_other_computer(LIST, "mac") == ["numpy==2.6.0", "torch==2.16.0"]


def test_packing_never_empties_a_folder_it_did_not_make(tmp_path):
    (tmp_path / "holiday.jpg").write_bytes(b"photo")
    with pytest.raises(ValueError, match="other files"):
        bundle.pack(tmp_path, "linux")
    assert fingerprint(tmp_path / "holiday.jpg")


def test_the_rest_of_the_code_cannot_download():
    for path in (ROOT / "sketch_vision").glob("*.py"):
        if path.name not in ("fetch.py", "bundle.py"):
            assert not re.search(r"urllib|requests\.|httpx|weights=\w+_Weights", path.read_text()), path.name


def test_the_model_library_is_told_to_stay_offline():
    ask = "import sketch_vision.vision, huggingface_hub.constants as c; print(c.HF_HUB_OFFLINE)"
    assert subprocess.run([sys.executable, "-c", ask], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip() == "True"
