"""Regenerate the random-removal, review-budget and field-ablation figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from figures import export, read
from shared import save


def removal():
    frame = read("02_random_removal").set_index("Unnamed: 0")
    fig, ax = plt.subplots(figsize=(9.6, 2.2), layout="constrained")
    for y, hazard in enumerate(("FIRE", "FALLING")):
        lo, hi, target = frame.loc[hazard]
        ax.hlines(y, 0, 32, color="#e3e9ea", lw=1)
        ax.hlines(y, lo, hi, color="#35678e", lw=4)
        ax.plot([lo, hi], [y, y], "|", color="#35678e", ms=12)
        ax.scatter(target, y, s=58, color="#c15529", zorder=4)
        ax.text(
            (lo + hi) / 2, y + 0.21, f"{lo:.1f}–{hi:.1f}%", ha="center", color="#26567e"
        )
        ax.text(
            target,
            y + 0.21,
            f"{target:.1f}%",
            ha="center",
            color="#ae4520",
            weight="bold",
        )
    ax.set(
        xlim=(0, 32), ylim=(-0.45, 1.65), yticks=[0, 1], yticklabels=["Fire", "Falling"]
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    export(fig, "figure_1_removal")


def budgets(study):
    # Estimate each list once from training rows. Report a subgroup of those same predictions.
    truth = study.labels
    hits = np.zeros((len(truth), 3), dtype=bool)
    for fit, test in study.splits(study.rows, 5):
        scores = study._category_scores(fit, test)
        labels = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        hits[test] = np.maximum.accumulate(
            np.take_along_axis(truth[test], labels, axis=1), axis=1
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), layout="constrained")
    rows = []
    for ax, (name, mask) in zip(
        axes,
        [
            ("A   All notices", np.ones(len(hits), bool)),
            (
                "B   Baby products",
                study.category_tags["BABY_PRODUCTS"].to_numpy().astype(bool),
            ),
        ],
    ):
        counts = hits[mask].sum(axis=0)
        n = int(mask.sum())
        rates = 100 * counts / n
        ax.barh([0, 1, 2], rates, color=["#b4c3cf", "#356552", "#d4dfc9"], height=0.6)
        for i, r in enumerate(rates):
            extra = counts[i] - counts[i - 1] if i else 0
            rows.append([name, n, i + 1, counts[i], extra])
            ax.text(r + 1.3, i, f"{r:.2f}%", va="center")
            if i:
                ax.text(
                    r / 2,
                    i,
                    f"+{extra:,}",
                    color="white" if i == 1 else "#253f37",
                    weight="bold",
                    va="center",
                    ha="center",
                )
        ax.set(
            yticks=[0, 1, 2],
            yticklabels=["1 label", "2 labels", "3 labels"],
            xlim=(0, 104),
        )
        ax.set_title(f"{name}   (n = {n:,})", loc="left", weight="bold")
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    save(
        pd.DataFrame(rows, columns=["sample", "n", "k", "hits", "extra_over_previous"]),
        "category_budget",
    )
    export(fig, "figure_2_budget")


def inputs():
    fields = read("03_input_ablation")
    values = list(fields.Hits.astype(int))
    values.append(int(read("appearance_check").hits.iloc[0]))
    labels = [
        "Category",
        "Category + name",
        "Category + appearance",
        "Category + name + appearance",
        "Appearance only",
    ]
    fig, ax = plt.subplots(figsize=(10, 3.1), layout="constrained")
    sequence = [0, 1, 3, 4, 2]
    for i, j in enumerate(sequence):
        r = 100 * values[j] / int(fields.Notices.iloc[0])
        ax.barh(i, r, color="#416753" if i < 3 else "#557da1", height=0.59)
        ax.text(r + 1, i, f"{r:.2f}%", va="center")
        ax.text(108, i, f"{values[j]:,}", ha="right", va="center")
    ax.set(
        yticks=range(5),
        yticklabels=[labels[j] for j in sequence],
        xlim=(0, 110),
        xticks=[],
    )
    ax.invert_yaxis()
    ax.text(0, -0.8, "Hit@2", weight="bold")
    ax.text(108, -0.8, "Matches", ha="right", weight="bold")
    ax.spines["bottom"].set_visible(False)
    export(fig, "figure_4_inputs")
