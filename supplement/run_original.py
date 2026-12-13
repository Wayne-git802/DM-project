"""Run a team export in a temporary copy with the original input layout."""

import argparse
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TASKS = {
    "fields": "01_fields.py",
    "classification": "02_classification.py",
    "ensembles": "03_ensembles.py",
}


def run(task):
    with TemporaryDirectory(prefix="group11_") as tmp:
        project = Path(tmp) / "recall_audit"
        shutil.copytree(HERE / "recall_audit", project)
        data = project / "data"
        data.mkdir(exist_ok=True)
        source = HERE.parent / "data"
        for name in ("dataset_corrected.json", "source_row_audit.jsonl"):
            with (
                gzip.open(source / (name + ".gz"), "rb") as src,
                (data / name).open("wb") as dest,
            ):
                shutil.copyfileobj(src, dest)
        shutil.copy2(source / "reconciliation_summary.json", data)
        subprocess.run(
            [sys.executable, "-u", str(project / TASKS[task])],
            cwd=tmp,
            env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1"},
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    run(parser.parse_args().task)
