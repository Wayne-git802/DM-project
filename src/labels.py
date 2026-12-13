"""Extra counts for the Group 11 report. Uses Python 3.9+ and only the standard library.

    python src/labels.py "path/to/Group11.zip"
    python src/labels.py "path/to/extracted_project"

Reads saved out-of-fold predictions. Does not train or change any model.
The optional --csv PATH writes the eleven rows used for the per-label analysis.
"""

import argparse
import collections
import csv
import gzip
import io
import json
import re
import zipfile
from pathlib import Path


def decode(name, data):
    return (gzip.decompress(data) if name.endswith(".gz") else data).decode("utf-8-sig")


def check(src, output=None):
    if src.is_file():
        with zipfile.ZipFile(src) as z:
            names = z.namelist()
            path = next(
                p for p in names if p.endswith("results/adaptive_predictions.csv")
            )
            prefix = path[: -len("results/adaptive_predictions.csv")]
            files = {p: decode(p, z.read(prefix + p)) for p in INPUTS}
    else:
        files = {p: decode(p, (src / p).read_bytes()) for p in INPUTS}

    def read_table(path):
        return list(csv.DictReader(io.StringIO(files[path])))

    source = json.loads(files[INPUTS[0]])
    data = {r["recall_number"]: r for r in source}
    pred = read_table(INPUTS[1])
    assert len(pred) == len(data) == len(source) == 6637
    assert {r["id"] for r in pred} == set(data)
    counts = collections.defaultdict(collections.Counter)
    power = []
    hits = [0, 0, 0]
    for p in pred:
        row = data[p["id"]]
        actual = set(row["hazard_classification"])
        ranks = [p["top" + str(i)] for i in (1, 2, 3)]
        assert len(set(ranks)) == 3
        for i in range(3):
            hits[i] += bool(actual.intersection(ranks[: i + 1]))
        assert bool(actual.intersection(ranks[:2])) == (p["fixed_hit"] == "True")
        if re.search(r"\bpower ?banks?\b", row["product_name"], re.I):
            power.append((p["id"], actual, ranks[0]))
        for h in actual:
            c = counts[h]
            c["n"] += 1
            c["first"] += h == ranks[0]
            c["second_only"] += h == ranks[1]
            c["top2"] += h in ranks[:2]
            c["top3"] += h in ranks
            c["adaptive"] += h in ranks[: int(p["k"])]
            c["fire_first"] += ranks[0] == "FIRE"
            c["fire_first_label_second"] += ranks[0] == "FIRE" and ranks[1] == h
    assert hits == [4174, 5415, 5895]
    for r in read_table(INPUTS[2]):
        assert all(
            counts[r["hazard"]][x] == int(r[x]) for x in ("n", "top2", "adaptive")
        )
    print("Notice hits at ranks 1, 2 and 3:", hits)
    print(
        "Power bank subset, FIRE present, FIRE first:",
        len(power),
        sum("FIRE" in a for _, a, _ in power),
        sum(t == "FIRE" for _, _, t in power),
    )
    rows = [dict(hazard=h, **counts[h]) for h in sorted(counts)]
    for row in rows:
        print(*row.values())
    print(
        "FALLING in keyword/cluster union but outside TF-IDF at 248:",
        [
            r["id"]
            for r in read_table(INPUTS[3])
            if r["fall"] == "True"
            and r["natural_Basic + cluster"] == "True"
            and r["budget248_TF-IDF"] == "False"
        ],
    )
    if output:
        with output.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0].keys())
            wr.writeheader()
            wr.writerows(rows)


INPUTS = [
    "data/dataset_corrected.json.gz",
    "results/adaptive_predictions.csv",
    "results/label_coverage.csv",
    "results/retrieval_audit.csv",
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    check(args.project, args.csv)
