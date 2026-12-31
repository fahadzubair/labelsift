"""Finds the drawing lessons in HowTo100M, a public list of 1.2 million how-to videos.

    python -m sketch_vision.find_lessons lessons.csv

It only reads the list. The videos belong to the people who made them, so none
are downloaded here, and none come with this project.
"""
import csv
import re
import sys
from collections import Counter

import pyarrow.parquet as parquet

from .fetch import need

DRAWING = re.compile(r"(draw|sketch)\b", re.IGNORECASE)


def lessons(rows: list[dict]) -> list[dict]:
    """The videos whose topic starts with "Draw" or "Sketch". Each video once."""
    found = {}
    for row in rows:
        if DRAWING.match(row["task_name"] or ""):
            found.setdefault(row["video_id"], {"video_id": row["video_id"], "topic": row["task_name"]})
    return list(found.values())


if __name__ == "__main__":
    rows = parquet.read_table(need("data/sources/howto100m.parquet"), columns=["video_id", "task_name"]).to_pylist()
    found = lessons(rows)
    topics = Counter(f["topic"] for f in found)
    print(f"{len({r['task_name'] for r in rows}):,} topics and {len(rows):,} videos. {len(found):,} are drawing lessons, on {len(topics)} topics:")
    for topic, n in topics.most_common():
        print(f"{n:5} {topic}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="") as f:
            out = csv.DictWriter(f, ["video_id", "topic"], lineterminator="\n")
            out.writeheader()
            out.writerows(found)
