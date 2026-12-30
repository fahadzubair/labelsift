"""Packs everything into one folder that installs and runs with no internet.

    python -m sketch_vision.bundle            for a Linux server
    python -m sketch_vision.bundle --for mac  or linux-arm

Run it on a computer with internet, carry the `bundle` folder across, then run
`sh install.sh` on the other side. The folder holds the models, every library as
a ready-made file, the code, some sample videos, and a list of fingerprints so
the other side can prove nothing was lost or changed on the way.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from packaging.requirements import Requirement

from .fetch import FILES, ROOT, fetch, fingerprint, need

# The names libraries use for each kind of computer
COMPUTERS = {
    "linux": [f"manylinux_2_{n}_x86_64" for n in (28, 27, 17)] + ["manylinux2014_x86_64"],
    "linux-arm": [f"manylinux_2_{n}_aarch64" for n in (28, 27, 17)] + ["manylinux2014_aarch64"],
    "mac": [f"macosx_{n}_0_arm64" for n in (15, 14, 13, 12, 11)] + ["macosx_10_13_universal2"],
}
PYTHON = "3.13"
INSTALL = """#!/bin/sh
# Installs the project from this folder. Never uses the internet.
set -eu
cd "$(dirname "$0")"
home="${1:-$HOME/sketch-vision}"
python="${PYTHON:-python3}"
"$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))' || { echo "This bundle needs Python 3.13. Point to it with PYTHON=/path/to/python3.13"; exit 1; }

echo "1/3 Checking that every file arrived unchanged"
"$python" check.py

echo "2/3 Installing the libraries from this folder"
mkdir -p "$home"
"$python" -m venv "$home/.venv"
"$home/.venv/bin/pip" install --quiet --disable-pip-version-check --no-index --find-links libraries -r requirements.txt

echo "3/3 Copying the code and the models"
cp -R sketch_vision models samples "$home/"
echo "Ready. Try: cd $home && .venv/bin/python -m sketch_vision.extract samples sketches"
"""
CHECK = '''"""Compares every file with the fingerprint it had when it was packed."""
import hashlib
import sys
from pathlib import Path

here = Path(__file__).parent
listed = dict(reversed(line.split("  ", 1)) for line in (here / "FINGERPRINTS").read_text().splitlines())
bad = []
for name, expected in listed.items():
    path = here / name
    if not path.is_file():
        bad.append(f"missing: {name}")
        continue
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            bad.append(f"changed: {name}")
found = {p.relative_to(here).as_posix() for p in here.rglob("*") if p.is_file()} - {"FINGERPRINTS"}
bad += [f"not on the list: {name}" for name in sorted(found - set(listed))]
if bad:
    sys.exit("\\n".join(bad))
print(f"{len(listed)} files, all unchanged")
'''


def for_other_computer(requirements: str, computer: str) -> list[str]:
    """The libraries the other computer needs. Some have a different version there, or aren't needed at all."""
    linux, machine = computer.startswith("linux"), {"linux": "x86_64", "linux-arm": "aarch64", "mac": "arm64"}[computer]
    there = {"sys_platform": "linux" if linux else "darwin", "platform_system": "Linux" if linux else "Darwin", "os_name": "posix",
             "platform_machine": machine,
             "python_version": PYTHON, "python_full_version": f"{PYTHON}.0"}
    all_of_them = [Requirement(line) for line in requirements.splitlines() if line]
    return [f"{r.name}{r.specifier}" for r in all_of_them if r.marker is None or r.marker.evaluate(there)]


def libraries(out: Path, computer: str):
    """Downloads every library for the other computer, at the exact versions this project was tested with."""
    asked = subprocess.run(["uv", "export", "--quiet", "--locked", "--no-dev", "--no-hashes", "--no-emit-project", "--no-annotate", "--no-header"],
                           cwd=ROOT, check=True, capture_output=True, text=True).stdout
    (out / "requirements.txt").write_text("\n".join(for_other_computer(asked, computer)) + "\n")
    command = ["uvx", "--python", PYTHON, "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:", "--python-version", PYTHON,
               "--dest", str(out / "libraries"), "-r", str(out / "requirements.txt")]
    if computer.startswith("linux"):
        command += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.run(command + [x for p in COMPUTERS[computer] for x in ("--platform", p)], check=True)


def seal(out: Path):
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "FINGERPRINTS")
    (out / "FINGERPRINTS").write_text("".join(f"{fingerprint(p)}  {p.relative_to(out).as_posix()}\n" for p in files))


def pack(out: Path, computer: str, root=ROOT):
    if out.exists() and any(out.iterdir()):
        if not (out / "FINGERPRINTS").exists():
            raise ValueError(f"{out} has other files in it. Choose an empty folder.")
        shutil.rmtree(out)
    (out / "libraries").mkdir(parents=True)
    libraries(out, computer)
    for name in (n for n in FILES if n.startswith("models/")):
        fetch(name, root)
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(need(name, root), out / name)
    for folder in ("sketch_vision", "samples"):
        shutil.copytree(root / folder, out / folder, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    (out / "install.sh").write_text(INSTALL)
    (out / "check.py").write_text(CHECK)
    seal(out)


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description="Pack the project for a computer with no internet")
    ask.add_argument("--for", dest="computer", choices=COMPUTERS, default="linux")
    ask.add_argument("--out", type=Path, default=ROOT / "bundle")
    given = ask.parse_args()
    pack(given.out, given.computer)
    size = sum(p.stat().st_size for p in given.out.rglob("*") if p.is_file())
    print(f"Packed {size / 1e9:.1f} GB into {given.out}. Copy the folder across and run: sh install.sh")
