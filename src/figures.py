"""Render extension figures from saved CSV outputs."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
folder = root / "figures"
folder.mkdir(exist_ok=True)


def read(n):
    return pd.read_csv(root / "results" / (n + ".csv"))


ink = "#142f40"
blue = "#225783"
aqua = "#148279"
red = "#b94c28"
grey = "#536777"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c0c9ce",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
    }
)


def export(fig, n):
    fig.savefig(
        folder / (n + ".png"),
        dpi=350,
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )
    plt.close(fig)


def sensitivity():
    r = read("sensitivity")
    cols = ["FALLING", "FIRE", "BURN", "CHOKING", "IMPACT", "CUTS", "POISONING"]
    rows = [
        ("TRANSPORTATION", "bicycle"),
        ("CLOTHING_ACCESSORIES", "pajama"),
        ("CLOTHING_ACCESSORIES", "hooded"),
        ("FURNITURE", "chair"),
        ("OTHER", "oil"),
        ("TOOLS_HARDWARE", "saw"),
    ]
    data = (
        r.pivot(index=["category", "term"], columns="hazard", values="delta")
        .loc[rows, cols]
        .values
        * 100
    )
    fig = plt.figure(figsize=(8.55, 4.95), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.85, 1], hspace=0.09, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    cmap = LinearSegmentedColormap.from_list("delta", [blue, "#fafafa", "#c15126"])
    ax.imshow(data, cmap=cmap, vmin=-12, vmax=12, aspect="auto")
    ax.set_yticks(
        range(len(rows)), ["Bicycle", "Pajama", "Hooded", "Chair", "Oil", "Saw"]
    )
    ax.set_xticks(
        range(len(cols)),
        ["Fall", "Fire", "Burn", "Choking", "Impact", "Cuts", "Poisoning"],
    )
    ax.tick_params(top=False, bottom=False, labeltop=True, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    for (i, j), v in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{v:+.1f}" if abs(v) >= 0.05 else "0",
            ha="center",
            va="center",
            color="white" if abs(v) > 6 else ink,
            fontweight="bold" if abs(v) > 5 else "normal",
        )
    ax.set_title("A    Change in hazard share after removal (percentage points)", pad=9)
    null = read("removal_draws")
    for j, (w, h, ttl) in enumerate(
        [
            ("pajama", "BURN", "B    Clothing · burn"),
            ("saw", "IMPACT", "C    Tools · impact"),
        ]
    ):
        ax = fig.add_subplot(gs[1, j])
        vals = 100 * null[w].to_numpy()
        obs = 100 * r[(r.term == w) & (r.hazard == h)].after.iloc[0]
        x, ct = np.unique(vals, return_counts=True)
        ax.bar(x, ct / 100, width=np.diff(x).min() * 0.88, color="#7fb2c3")
        ax.axvline(obs, color=red, lw=2)
        ax.set(
            xlim=(min(obs, x.min()) - 0.7, x.max() + 0.7),
            ylim=(0, ct.max() / 100 * 1.25),
        )
        ax.text(
            obs - 0.20 if j else obs + 0.14,
            ct.max() / 100 * 1.03,
            f"{w.capitalize()} removed\n{obs:.1f}%",
            color=red,
            ha="right" if j else "left",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            bbox=dict(fc="white", alpha=0.88, ec="none", pad=1),
        )
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.grid(axis="y", color="#e5e9ef")
        ax.set_title(ttl)
    export(fig, "figure_3_subgroups")


def adaptive():
    a = read("adaptive")
    c = read("adaptive_curve").sort_values("mean_k")
    fig, (ax, b) = plt.subplots(
        1,
        2,
        figsize=(8.55, 3.15),
        gridspec_kw={"width_ratios": [1.65, 1]},
        layout="constrained",
    )
    ax.plot(c.mean_k, 100 * c.hit_rate, "o-", color=aqua, ms=5)
    ax.plot(a.mean_k[:3], 100 * a.hit_rate[:3], "o--", color=blue, ms=6)
    for i, label in enumerate(["Top 1", "Top 2", "Top 3"]):
        ax.annotate(
            label,
            (a.mean_k[i], 100 * a.hit_rate[i]),
            xytext=[(3, 6), (9, -11), (-35, -15)][i],
            textcoords="offset points",
            color=blue,
        )
    ax.scatter(
        [a.mean_k[3]], [100 * a.hit_rate[3]], s=70, c=red, edgecolor="white", zorder=4
    )
    ax.annotate(
        f"Adaptive\n{a.hit_rate[3]:.2%}",
        xy=(a.mean_k[3], a.hit_rate[3] * 100),
        xytext=(1.09, 84),
        arrowprops={"arrowstyle": "->", "color": red},
        color=red,
        fontweight="bold",
    )
    ax.set(
        ylim=(60, 91),
        xlim=(0.93, 3.07),
        xlabel="Average labels per notice",
        ylabel="Notice hit rate (%)",
    )
    ax.grid(axis="y", color="#dce4e9")
    ax.set_title("A    Coverage and review workload")
    ns = a.loc[3, ["k1", "k2", "k3"]].to_numpy(float)
    b.bar([1, 2, 3], ns / 6637 * 100, color=[blue, aqua, "#66879e"], width=0.62)
    for j, v in enumerate(ns):
        b.text(
            j + 1,
            v / 6637 * 100 + 1.6,
            f"{v:,.0f}\n{v / 6637:.1%}",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    b.set(xticks=[1, 2, 3], yticks=[], ylim=(0, 62), xlabel="Labels per notice")
    b.set_title("B    Adaptive list sizes")
    export(fig, "adaptive")


def retrieval():
    r = (
        read("retrieval")
        .set_index("method")
        .loc[["Basic + cluster", "Basic + TF-IDF", "Basic + SBERT", "TF-IDF", "SBERT"]]
    )
    fig, ax = plt.subplots(figsize=(8.4, 2.16), layout="constrained")
    y = np.arange(len(r))
    ax.barh(y, r.new_falls, height=0.64, color=aqua)
    ax.barh(y, -r.lost_falls, height=0.64, color=red)
    ax.axvline(0, color=ink, lw=0.9)
    for i, row in enumerate(r.itertuples()):
        ax.text(
            row.new_falls + 0.5,
            i,
            f"+{row.new_falls}",
            va="center",
            color=aqua,
            fontweight="bold",
        )
        if row.lost_falls:
            ax.text(
                -row.lost_falls - 0.5,
                i,
                f"−{row.lost_falls}",
                ha="right",
                va="center",
                color=red,
                fontweight="bold",
            )
        ax.text(20, i, str(row.falls), ha="center", va="center", fontweight="bold")
    ax.set(
        yticks=y,
        yticklabels=r.index,
        xticks=[],
        xlim=(-14, 22),
        ylim=(len(y) - 0.5, -0.5),
    )
    ax.spines["bottom"].set_visible(False)
    for xx, label, c in [(-6, "Lost", red), (7, "Added", aqua), (20, "Total", ink)]:
        ax.text(xx, -0.73, label, ha="center", color=c, fontweight="bold")
    export(fig, "retrieval")


def report_label_recall():
    """Plot Figure 5 using label ranks from the saved out-of-fold predictions."""
    ranks = (
        read("prediction_ranks")
        .set_index("hazard")
        .loc[["FIRE", "BURN", "IMPACT", "HEAT_RELATED_EXPLOSION"]]
    )
    positions = np.arange(len(ranks))
    with plt.rc_context(
        {"text.color": "black", "xtick.color": "black", "ytick.color": "black"}
    ):
        fig, ax = plt.subplots(figsize=(6.5, 2.36), layout="constrained")
        for column, offset, color, label in [
            ("first", -0.23, "#A1C4E0", "Top-1"),
            ("top2", 0, "#25877E", "Top-2"),
            ("top3", 0.23, "#214F77", "Top-3"),
        ]:
            recall = ranks[column] / ranks["n"]
            ax.barh(positions + offset, recall, height=0.18, color=color, label=label)
            if column == "top2":
                for y, value in zip(positions, recall):
                    ax.text(
                        value + 0.014,
                        y,
                        f"{value:.1%}",
                        va="center",
                        fontweight="bold",
                        fontsize=9,
                    )
        ax.set(
            xlim=(0, 1.08),
            xticks=np.linspace(0, 1, 6),
            yticks=positions,
            yticklabels=["Fire", "Burn", "Impact", "Heat-related explosion"],
        )
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color="#DDE5EC")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
        export(fig, "figure_5_label_recall")


def report_list_size():
    """Plot Figure 6 using the fixed and adaptive lists from the same model."""
    scores = read("adaptive").set_index("method")
    fixed = scores.loc[["Top-1", "Top-2", "Top-3"]]
    adaptive_row = scores.loc["Adaptive"]
    with plt.rc_context(
        {
            "text.color": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.labelcolor": "black",
        }
    ):
        fig, ax = plt.subplots(figsize=(6.5, 2.57), layout="constrained")
        ax.plot(fixed.mean_k, 100 * fixed.hit_rate, "o-", color="#214F77", lw=1.7, ms=5)
        for name, offset in zip(fixed.index, ((6, 10), (6, -11), (7, 4))):
            row = fixed.loc[name]
            ax.annotate(
                name,
                (row.mean_k, 100 * row.hit_rate),
                xytext=offset,
                textcoords="offset points",
            )
        point = (adaptive_row.mean_k, 100 * adaptive_row.hit_rate)
        ax.scatter(*point, marker="s", s=37, color="#B85A24", zorder=3)
        ax.annotate(
            f"Adaptive\n{adaptive_row.mean_k:.3f} labels, {adaptive_row.hit_rate:.2%}",
            xy=point,
            xytext=(point[0] - 0.40, point[1] + 5.0),
            ha="center",
            arrowprops={"arrowstyle": "-", "color": "#B85A24"},
        )
        ax.set(
            xlim=(0.96, 3.28),
            ylim=(60, 91),
            xticks=[1, 1.5, 2, 2.5, 3],
            yticks=np.arange(60, 91, 5),
            xlabel="Mean number of predicted labels",
            ylabel="Hit rate",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.grid(axis="y", color="#DDE5EC")
        export(fig, "figure_6_list_size")


if __name__ == "__main__":
    sensitivity()
    adaptive()
    retrieval()
    report_label_recall()
    report_list_size()
