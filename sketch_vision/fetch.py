"""The packing list: every model and data file the project uses.

    python -m sketch_vision.fetch          everything, about 2 GB
    python -m sketch_vision.fetch models   only the models, about 1.4 GB

This is the only part of the project that uses the internet. Everything else reads
these files from disk, so it also runs where there is no connection. Each file
is pinned to one exact version and checked against its fingerprint (SHA-256).
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS, SOURCES = ROOT / "models", ROOT / "data" / "sources"

_HUB = "https://huggingface.co"
_OWL = f"{_HUB}/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d"
_CLIP = f"{_HUB}/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
_DRAWINGS = f"{_HUB}/datasets/kmewhort/tu-berlin-svgs/resolve/8a57a3124b980bf171ddeaecb5fb2b7a39374689/data"
_SKETCHES = f"{_HUB}/datasets/songweig/imagenet_sketch/resolve/0d8b8b5380efe50baae075842505918ad43c88fe/data/ImageNet-Sketch.zip"

# Where each file goes: (where it comes from, its fingerprint)
FILES = {
    "data/EuroSAT_RGB.zip": ("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
        "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"),
    "data/sources/imagenet-sketch-20.zip": (_SKETCHES,
        "1793d67e66bd7b66896fb56a739de8301e5a0e3fe421aa37de7b80f8b03b9fa8"),
    "data/sources/howto100m.parquet": (f"{_HUB}/datasets/TornadoLabs/howto100m/resolve/d9aeee0b462321f4b7b9d040df878070675513f8/captions.parquet",
        "7b625d58832f70737a898c77c2feb2ed71ac2f6774ed935e5b4f21bf3c481687"),
    "models/owl/added_tokens.json": (f"{_OWL}/added_tokens.json",
        "e5dc0da35d20111e8ff3fdfc03682beca23d5f94ed74331bce81786b2636a24f"),
    "models/owl/config.json": (f"{_OWL}/config.json",
        "ba9df8c25a4b8461887dd0a93d9252c9cd84697fe8d49a9d8794ce409af9acb2"),
    "models/owl/merges.txt": (f"{_OWL}/merges.txt",
        "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    "models/owl/model.safetensors": (f"{_OWL}/model.safetensors",
        "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"),
    "models/owl/preprocessor_config.json": (f"{_OWL}/preprocessor_config.json",
        "cf3e396635b797ee1a464e1b2836e98748f8edac19e89aaa2c93b55ac15b0064"),
    "models/owl/special_tokens_map.json": (f"{_OWL}/special_tokens_map.json",
        "d6e2b9cf664efbad2d22998b8d3da986abcbeed3e0825ad33605c9401f9cf73e"),
    "models/owl/tokenizer_config.json": (f"{_OWL}/tokenizer_config.json",
        "b55cda6198e152ded427c8a9b3faf1cccf27a7fa080697a62f6ff143f511f44f"),
    "models/owl/vocab.json": (f"{_OWL}/vocab.json",
        "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    "models/clip/config.json": (f"{_CLIP}/config.json",
        "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770"),
    "models/clip/merges.txt": (f"{_CLIP}/merges.txt",
        "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85"),
    "models/clip/preprocessor_config.json": (f"{_CLIP}/preprocessor_config.json",
        "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd"),
    "models/clip/pytorch_model.bin": (f"{_CLIP}/pytorch_model.bin",
        "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"),
    "models/clip/special_tokens_map.json": (f"{_CLIP}/special_tokens_map.json",
        "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf"),
    "models/clip/tokenizer.json": (f"{_CLIP}/tokenizer.json",
        "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842"),
    "models/clip/tokenizer_config.json": (f"{_CLIP}/tokenizer_config.json",
        "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad"),
    "models/clip/vocab.json": (f"{_CLIP}/vocab.json",
        "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363"),
    "models/resnet/resnet18-f37072fd.pth": ("https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "models/resnet/resnet50-11ad3fa6.pth": ("https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
        "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"),
    "data/sources/caltech-101.zip": ("https://data.caltech.edu/api/records/mzrjq-6wc02/files/caltech-101.zip/content",
        "331234750fc7f77520e50d9565e8b6907b03565e30320da1401130db08c61f91"),
    "data/sources/test-00000-of-00001-b19696ebe284f686.parquet": (f"{_DRAWINGS}/test-00000-of-00001-b19696ebe284f686.parquet",
        "cc415558cc96630e23e5a38e84632947d64a97e952336b226d439766cf4fa544"),
    "data/sources/train-00000-of-00001-2105d48cd919977d.parquet": (f"{_DRAWINGS}/train-00000-of-00001-2105d48cd919977d.parquet",
        "83f61c1112d7b558ba5ac96ecc2c0dc2b11d8f3f82935bd8f62c4f51593bc3b3"),
}


# ImageNet-Sketch folders for our 20 subjects. The full archive is 7.6 GB and we need 4% of it.
SKETCH_FOLDERS = {
    "n02690373": "airplane", "n04552348": "airplane", "n02219486": "ant",
    "n02276258": "butterfly", "n02277742": "butterfly", "n02279972": "butterfly",
    "n02280649": "butterfly", "n02281406": "butterfly", "n02281787": "butterfly",
    "n03976467": "camera", "n04069434": "camera",
    "n01978287": "crab", "n01978455": "crab", "n01980166": "crab", "n01981276": "crab",
    "n01697457": "crocodile", "n01698640": "crocodile",
    "n01871265": "elephant", "n02504013": "elephant", "n02504458": "elephant",
    "n02346627": "hedgehog", "n01877812": "kangaroo", "n03642806": "laptop", "n03832673": "laptop",
    "n01983481": "lobster", "n01984695": "lobster", "n02510455": "panda",
    "n03452741": "piano", "n04515003": "piano", "n07873807": "pizza", "n01514668": "rooster",
    "n02981792": "sailboat", "n04147183": "sailboat", "n04612504": "sailboat", "n01770393": "scorpion",
    "n01664065": "sea turtle", "n01665541": "sea turtle", "n07745940": "strawberry", "n04507155": "umbrella",
}


class _Remote(io.RawIOBase):
    """A file on the internet that is read piece by piece, so a zip can be opened without downloading it."""

    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as answer:
            self.url, self.size, self.at = answer.url, int(answer.headers["Content-Length"]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def tell(self):
        return self.at

    def readinto(self, buffer):
        end = min(self.at + len(buffer), self.size)
        if end <= self.at:
            return 0
        ask = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end - 1}"})
        with urllib.request.urlopen(ask) as answer:
            piece = answer.read()
        buffer[:len(piece)] = piece
        self.at += len(piece)
        return len(piece)


def _some_sketches(url, path: Path):
    """Copies only our subjects out of the big archive. The same input always gives the same file."""
    with zipfile.ZipFile(io.BufferedReader(_Remote(url), 8 << 20)) as z, zipfile.ZipFile(path, "w") as out:
        for item in sorted((i for i in z.infolist() if not i.is_dir()), key=lambda i: i.header_offset):
            folder, name = Path(item.filename).parts[-2:]
            if folder in SKETCH_FOLDERS:
                out.writestr(zipfile.ZipInfo(f"{SKETCH_FOLDERS[folder]}/{folder}-{name}"), z.read(item))


def fingerprint(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str, root=ROOT) -> str:
    url, expected = FILES[name]
    path = root / name
    if path.exists() and fingerprint(path) == expected:
        return f"already here  {name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    (_some_sketches if url == _SKETCHES else urllib.request.urlretrieve)(url, part)
    if fingerprint(part) != expected:
        part.unlink()
        raise ValueError(f"{name} is not the file we expected. It was damaged on the way, or changed at the source.")
    part.replace(path)
    return f"fetched       {name}"


def need(name: str, root=ROOT) -> Path:
    """The path of a file we rely on, or a helpful message. Never downloads."""
    path = root / name
    if not path.exists():
        raise FileNotFoundError(f"{name} is missing. On a computer with internet, run: python -m sketch_vision.fetch")
    return path


if __name__ == "__main__":
    wanted = [n for n in FILES if n.startswith(sys.argv[1] if len(sys.argv) > 1 else "")]
    if not wanted:
        sys.exit("Say models, data, or nothing for both")
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(fetch, wanted):
            print(line, flush=True)
