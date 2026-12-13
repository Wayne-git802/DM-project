"""Read the reconciled notices and prepare shared product text and split groups."""

import gzip
import json
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

PRODUCT_TEXT_FIELDS = ("product_name", "visual_product_description")

# The newer notices explicitly refer to the earlier recalls on cpsc.gov.
LINKED_NOTICE_SERIES = (
    ("08-073", "17-094"),  # Carrier PTACs and heat pumps
    ("05-226", "06-030"),  # Mountain Buggy jogging strollers
)

OUTCOME_WORDS = re.compile(
    r"\b(?:hazards?|recalled?|recalls?|poses?|risks? of|unsafe|danger(?:ous)?|"
    r"overheat\w*|chok\w*|strangl\w*|poison\w*|injur\w*|lacerat\w*|"
    r"electrocut\w*|amputat\w*|entrapment|malfunction\w*|fail(?:ure|s|ed)|"
    r"detach(?:ed|es|ment)|crack(?:ed|s)|catch(?:es|ing)? fire|fire risk|"
    r"violate\w*|non[- ]compli\w*|consumer reports?|refund\w*|warranty|stop using)\b",
    re.I,
)


def normalized_official_names(records):
    names = records["official"].map(lambda item: item.get("product_name") or "")
    return names.str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()


def announcement_groups(records):
    names = normalized_official_names(records)
    numbers = records["recall_number"]
    groups = ("name:" + names).where(names.ne(""), "notice:" + numbers)
    for series in LINKED_NOTICE_SERIES:
        linked_groups = groups[numbers.isin(series)]
        groups.loc[groups.isin(linked_groups)] = f"series:{series[0]}"
    return groups


def remove_outcome_sentences(variants):
    return [
        value
        for text in variants
        if (
            value := " ".join(
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?;])\s+", text)
                if sentence.strip() and not OUTCOME_WORDS.search(sentence)
            )
        )
    ]


def product_text_variants(records):
    return {
        field: records["text_variants"].map(
            lambda variants: remove_outcome_sentences(variants[field])
        )
        for field in PRODUCT_TEXT_FIELDS
    }


def _open_snapshot(directory, filename):
    path = Path(directory) / filename
    if path.is_file():
        return path.open(encoding="utf-8")
    return gzip.open(str(path) + ".gz", mode="rt", encoding="utf-8")


def load_notices(directory=DATA_DIR):
    """Load one row per official CPSC notice."""
    with _open_snapshot(directory, "dataset_corrected.json") as stream:
        rows = json.load(stream)
    notices = pd.DataFrame(rows)
    numbers = notices["recall_number"]
    if numbers.isna().any() or numbers.eq("").any() or not numbers.is_unique:
        raise ValueError("Expected one record per nonempty official recall number.")
    return notices


def load_audit(directory=DATA_DIR):
    """Read the cleaning counts and source-row linkage decisions."""
    with _open_snapshot(directory, "reconciliation_summary.json") as stream:
        summary = json.load(stream)
    with _open_snapshot(directory, "source_row_audit.jsonl") as stream:
        ledger = pd.DataFrame(json.loads(line) for line in stream)
    if len(ledger) != summary["raw_rows"] or not ledger["source_row"].is_unique:
        raise ValueError("Source audit rows do not match the recorded snapshot.")
    return summary, ledger
