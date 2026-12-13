"""Apriori rules for category, appearance and recall wording."""

import re
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

from .data import product_text_variants

RULE_COLUMNS = [
    "Product category",
    "Hazard label",
    "Category notices",
    "Joint notices",
    "Support",
    "Category share",
    "Overall share",
    "Lift",
]


def apriori_counts(transactions, minimum_joint, max_len):
    if len(transactions) < minimum_joint:
        return {}
    frequent = apriori(
        transactions,
        min_support=minimum_joint / len(transactions),
        use_colnames=True,
        max_len=max_len,
    )
    return {
        itemset: round(support * len(transactions))
        for support, itemset in frequent[["support", "itemsets"]].itertuples(
            index=False, name=None
        )
    }


def category_hazard_rules(categories, hazards, minimum_joint=30):
    transactions = pd.concat(
        [categories.add_prefix("C:"), hazards.add_prefix("H:")], axis=1
    )
    counts = apriori_counts(transactions, minimum_joint, max_len=2)
    rules = []
    for category, hazard in product(categories.columns, hazards.columns):
        left, right = f"C:{category}", f"H:{hazard}"
        joint = counts.get(frozenset((left, right)), 0)
        if not joint:
            continue
        category_count = counts[frozenset((left,))]
        confidence = joint / category_count
        frequency = counts[frozenset((right,))] / len(transactions)
        rules.append(
            (
                category,
                hazard,
                category_count,
                joint,
                joint / len(transactions),
                confidence,
                frequency,
                confidence / frequency,
            )
        )
    return pd.DataFrame(rules, columns=RULE_COLUMNS)


def highlight_rules(rules):
    """Keep one frequently occurring, above-average specific hazard per category."""
    eligible = rules[
        rules["Hazard label"].ne("OTHER")
        & rules["Category share"].ge(0.20)
        & rules["Lift"].gt(1)
    ]
    return eligible.sort_values(
        ["Lift", "Joint notices", "Product category", "Hazard label"],
        ascending=[False, False, True, True],
    ).drop_duplicates("Product category")


HAZARD_BOILERPLATE = re.compile(
    r"\b(?:pos(?:e|es|ing)|present(?:s|ing)?|creat(?:e|es|ing))\s+"
    r"(?:(?:\w[\w-]*\s+){0,7})(?:hazards?|risks?)\b",
    re.I,
)
RECALL_STOP_WORDS = ENGLISH_STOP_WORDS | {
    "cpsc",
    "consumer",
    "consumers",
    "hazard",
    "hazards",
    "injury",
    "injuries",
    "product",
    "products",
    "recall",
    "recalls",
    "recalled",
    "recalling",
    "risk",
    "risks",
    "posing",
    "poses",
    "potential",
    "potentially",
    "reports",
    "reported",
    "incidents",
    "report",
}


def _text(records, field):
    return records["text_variants"].map(
        lambda variants: " ".join(variants[field]).strip()
    )


def _encode(text, rows, stop_words, minimum):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=minimum,
        max_df=0.6,
        stop_words=sorted(stop_words),
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit(text.iloc[rows])
    return vectorizer.get_feature_names_out(), vectorizer.transform(text)


def _select(matrix, rows, minimum):
    local = matrix[rows]
    appearances = np.asarray(local.getnnz(axis=0)).ravel()
    weights = np.asarray(local.sum(axis=0)).ravel()
    eligible = np.flatnonzero(appearances >= minimum)
    ranked = np.lexsort((eligible, -weights[eligible]))
    return eligible[ranked[:160]]


def _binary_frame(matrix, rows, selected, prefix):
    return pd.DataFrame(
        matrix[rows][:, selected].toarray() > 0,
        columns=[prefix + str(index) for index in selected],
    )


def _compare(cue, event):
    a, n = int((cue & event).sum()), int(cue.sum())
    b, m = int((~cue & event).sum()), int((~cue).sum())
    share = a / n if n else np.nan
    baseline = (a + b) / (n + m) if n + m else np.nan
    return {
        "Matched with term": a,
        "Notices with term": n,
        "Matched without term": b,
        "Notices without term": m,
        "With term": share,
        "Without term": b / m if m else np.nan,
        "Lift in group": share / baseline if baseline else np.nan,
    }


def _mask(records, column):
    encoder = MultiLabelBinarizer()
    values = encoder.fit_transform(records[column]).astype(bool)
    return dict(zip(encoder.classes_, values.T, strict=True))


def discover_rules(records):
    """Mine word-presence itemsets and return both stages of pooled rules."""
    appearance = _text(records, "visual_product_description")
    recall = _text(records, "recall_description")
    pair_rows = np.flatnonzero((appearance.ne("") & recall.ne("")).to_numpy())
    recall_rows = np.flatnonzero(recall.ne("").to_numpy())
    recall_terms = recall.map(lambda text: HAZARD_BOILERPLATE.sub(" ", text))
    appearance_words, appearance_matrix = _encode(
        appearance, pair_rows, ENGLISH_STOP_WORDS, 12
    )
    failure_words, failure_matrix = _encode(
        recall_terms, recall_rows, RECALL_STOP_WORDS, 8
    )
    categories = _mask(records, "product_classification")
    hazards = _mask(records, "hazard_classification")

    stage_one = []
    by_context = defaultdict(set)
    for category, belongs in categories.items():
        rows = pair_rows[belongs[pair_rows]]
        candidate_words = _select(appearance_matrix, rows, 24)
        visual = _binary_frame(appearance_matrix, rows, candidate_words, "v")
        labels = pd.DataFrame(
            {"h:" + hazard: mask[rows] for hazard, mask in hazards.items()}
        )
        frequent = apriori_counts(pd.concat([visual, labels], axis=1), 20, max_len=2)
        for items in frequent:
            if len(items) != 2:
                continue
            h, v = sorted(items)
            if not (h.startswith("h:") and v.startswith("v")) or h == "h:OTHER":
                continue
            counts = _compare(visual[v].to_numpy(), labels[h].to_numpy())
            if min(counts["Notices with term"], counts["Notices without term"]) < 30:
                continue
            if counts["With term"] <= counts["Without term"]:
                continue
            stage_one.append(
                {
                    "Product category": category,
                    "Hazard label": h[2:],
                    "Appearance term": str(appearance_words[int(v[1:])]),
                    **counts,
                }
            )
            by_context[category, h[2:]].add(int(v[1:]))

    stage_two = []
    for (category, hazard), visual_terms in by_context.items():
        belongs = categories[category] & hazards[hazard]
        rows = pair_rows[belongs[pair_rows]]
        if len(rows) < 36:
            continue
        failure_terms = _select(failure_matrix, rows, 12)
        visual = _binary_frame(appearance_matrix, rows, sorted(visual_terms), "v")
        failure = _binary_frame(failure_matrix, rows, failure_terms, "r")
        frequent = apriori_counts(pd.concat([visual, failure], axis=1), 12, max_len=2)
        for items in frequent:
            if len(items) != 2:
                continue
            r, v = sorted(items)
            if not (r.startswith("r") and v.startswith("v")):
                continue
            counts = _compare(visual[v].to_numpy(), failure[r].to_numpy())
            if min(counts["Notices with term"], counts["Notices without term"]) < 12:
                continue
            if counts["With term"] - counts["Without term"] < 0.15:
                continue
            stage_two.append(
                {
                    "Product category": category,
                    "Hazard label": hazard,
                    "Appearance term": str(appearance_words[int(v[1:])]),
                    "Recall term": str(failure_words[int(r[1:])]),
                    **counts,
                }
            )

    coverage = {
        "Notices": len(records),
        "Recall text present": len(recall_rows),
        "Both raw text fields present": len(pair_rows),
        "Raw appearance missing": int(appearance.eq("").sum()),
    }
    return coverage, pd.DataFrame(stage_one), pd.DataFrame(stage_two)


def compare_case_rules(records):
    """Recount the selected word families with raw and sentence-filtered appearance."""
    raw = _text(records, "visual_product_description")
    filtered = product_text_variants(records)["visual_product_description"].map(
        " ".join
    )
    raw_recall = _text(records, "recall_description")
    recall = raw_recall.map(lambda t: HAZARD_BOILERPLATE.sub(" ", t))
    categories = _mask(records, "product_classification")
    hazards = _mask(records, "hazard_classification")

    recall_drawstring_and_hood = (
        recall.str.contains(r"\bdrawstrings?\b", case=False)
        & recall.str.contains(r"\bhood\b", case=False)
    ).to_numpy()
    recall_break = recall.str.contains(r"\bbreak\b", case=False).to_numpy()
    clothing = categories["CLOTHING_ACCESSORIES"]
    choking = hazards["CHOKING"]
    sitting_furniture = categories["FURNITURE"]
    falling = hazards["FALLING"]
    checks = []
    for mode, appearance in (
        ("Raw appearance", raw),
        ("Filtered appearance", filtered),
    ):
        # Keep the same source coverage for both versions even if phrase cleaning empties a recall string.
        valid = appearance.ne("").to_numpy() & raw_recall.ne("").to_numpy()
        drawstring = appearance.str.contains(r"\bdrawstrings?\b", case=False).to_numpy()
        seat = appearance.str.contains(r"\bseat\b", case=False).to_numpy()
        for name, group, cue, event in (
            ("Clothing. Drawstring to CHOKING", clothing, drawstring, choking),
            (
                "Clothing + CHOKING. Recall mentions drawstring and hood",
                clothing & choking,
                drawstring,
                recall_drawstring_and_hood,
            ),
            ("Furniture. Seat to FALLING", sitting_furniture, seat, falling),
            (
                "Furniture + FALLING. Recall mentions break",
                sitting_furniture & falling,
                seat,
                recall_break,
            ),
        ):
            select = group & valid
            checks.append(
                {
                    "Case": name,
                    "Appearance": mode,
                    **_compare(cue[select], event[select]),
                }
            )
    return pd.DataFrame(checks)


def transportation_bicycle_comparison(records, categories, hazards):
    """Check how named bicycle recalls change transportation's category rules."""
    transportation = categories["TRANSPORTATION"]
    names = records["official"].map(lambda item: item.get("product_name") or "")
    bicycles = transportation & names.str.contains(
        r"\bbicycles?\b", case=False, regex=True
    )
    comparisons = []
    for name, keep in (
        ("All transportation", np.ones(len(records), dtype=bool)),
        ("Without named bicycle recalls", ~bicycles),
    ):
        remaining = transportation & keep
        counts = hazards.loc[remaining, ["FALLING", "FIRE", "CRASH"]].sum()
        rules = category_hazard_rules(categories.loc[keep], hazards.loc[keep])
        passed = rules.loc[
            rules["Product category"].eq("TRANSPORTATION")
            & rules["Hazard label"].ne("OTHER")
            & rules["Category share"].ge(0.20)
            & rules["Lift"].gt(1)
        ].sort_values("Lift", ascending=False)
        comparisons.append(
            {
                "Transportation subset": name,
                "Notices": int(remaining.sum()),
                "FALLING": int(counts["FALLING"]),
                "FALLING share": counts["FALLING"] / remaining.sum(),
                "FIRE share": counts["FIRE"] / remaining.sum(),
                "Hazards passing screen": ", ".join(passed["Hazard label"]),
            }
        )
    return pd.DataFrame(comparisons)
