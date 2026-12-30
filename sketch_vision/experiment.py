"""Makes a messy collection, cleans it, checks the cleaning, and measures its effect.

    python -m sketch_vision.experiment            the reported results
    python -m sketch_vision.experiment --practice the collection the settings were chosen on
"""
import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from . import clean, data, mess, train

RESULTS = Path(__file__).parent.parent / "results"
SEEDS = range(5)
REASON = {"unreadable": "unreadable", "spoiled": "spoiled", "test_copy": "in the test set", "copy": "copy", "wrong_label": "wrong label"}


def score(key: list[dict], report: list[dict]) -> dict:
    """Compares the report with the answer key."""
    removed = {r["file"] for r in report}
    alive = Counter(k["source"] for k in key if k["file"] not in removed)
    # With two equal copies it doesn't matter which one stays, only that one goes.
    # A copy is found when it is gone, or when its twin is.
    caught = {k["file"] for k in key if k["file"] in removed or (k["fault"] == "copy" and alive[k["source"]] <= 1)}
    faults = {f: [k for k in key if k["fault"] == f] for f in REASON}
    twins = {k["source"] for k in faults["copy"]}
    good = [k for k in key if k["fault"] == "none"]
    lost = [k for k in good if k["file"] in removed and not (k["source"] in twins and alive[k["source"]] >= 1)]
    by_class = Counter(k["truth"] for k in good)
    lost_by_class = Counter(k["truth"] for k in lost)
    return {
        "photos": len(key), "removed": len(removed),
        "found": {f: {"planted": len(ks), "found": sum(k["file"] in caught for k in ks)} for f, ks in faults.items()},
        "good_photos": len(good), "good_photos_lost": len(lost),
        "good_photos_lost_by_class_percent": {c: round(100 * lost_by_class[c] / by_class[c], 1) for c in sorted(by_class)},
    }


def versions(key, report, seed) -> dict[str, list[str]]:
    """The four collections to train on. Files that don't open can't be used by any of them."""
    usable = [k["file"] for k in key if k["fault"] != "unreadable"]
    removed = {r["file"] for r in report}
    cleaned = [f for f in usable if f not in removed]
    chosen = np.random.default_rng(1000 + seed).choice(len(usable), len(cleaned), replace=False)
    return {"messy": usable, "random": [usable[i] for i in sorted(chosen)], "cleaned": cleaned,
            "perfect": [k["file"] for k in key if k["fault"] == "none"]}


def run(group: str, seeds=SEEDS):
    folder = data.DATA / group
    loaded = data.load([group, f"{group}_test"])
    test = loaded[f"{group}_test"]
    mess.save(mess.make(loaded[group], test, seed=group), folder)
    test_photos = np.stack([np.asarray(p) for p, _ in test])

    report = clean.clean(folder / "photos", test_photos)
    with (folder / "answer_key.csv").open(newline="") as f:  # Opened only now, after the cleaning is done.
        key = list(csv.DictReader(f))
    result = score(key, report)
    print(json.dumps(result, indent=1), flush=True)

    files, photos, _ = clean.read(folder / "photos")
    at = {f: i for i, f in enumerate(files)}
    names = sorted({label for _, label in test})
    test_y = [names.index(label) for _, label in test]
    right = {}
    for seed in seeds:
        for name, chosen in versions(key, report, seed).items():
            y = [names.index(f.split("/")[0]) for f in chosen]
            model = train.fine_tune(photos[[at[f] for f in chosen]], y, len(names), seed)
            right.setdefault(name, {"photos": len(chosen), "accuracy": []})
            right[name]["accuracy"].append(round(100 * train.accuracy(model, test_photos, test_y), 2))
            print(seed, name, right[name]["accuracy"][-1], flush=True)
    for r in right.values():
        r["average"] = round(statistics.mean(r["accuracy"]), 2)
    result |= {"test_photos": len(test), "training": right}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{group}.json").write_text(json.dumps(result, indent=2) + "\n")
    clean.write(report, RESULTS / f"{group}-report.csv")


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--practice", action="store_true")
    run("practice", range(1)) if ask.parse_args().practice else run("final")
