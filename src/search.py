"""Representation, cluster and retrieval extensions."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from baseline import transportation_and_bicycle_masks
from recall_project.association import compare_case_rules, discover_rules
from recall_project.clustering import MODEL_ID, embed_variants
from shared import HERE, C, H, X, Y, d, fields, names, save, text, write_table


def sbert_scores(rows, refresh=False):
    # Cache raw cosine scores for offline replay. Check notice IDs and exact inputs.
    query = "bicycle bicycles bike bikes e-bike ebike"
    cache = HERE.parent / "data" / "sbert_cosines.npz"
    selected = {
        key: col.loc[rows].reset_index(drop=True) for key, col in fields.items()
    }
    key = hashlib.sha256(
        json.dumps(
            [
                query,
                d.recall_number.loc[rows].tolist(),
                *[v.tolist() for v in selected.values()],
            ],
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    if cache.exists() and not refresh:
        with np.load(cache, allow_pickle=False) as z:
            assert str(z["signature"]) == key
            return z["scores"]
    vec = embed_variants(
        {
            k: pd.concat([v, pd.Series([[query]])], ignore_index=True)
            for k, v in selected.items()
        },
        os.environ.get("RECALL_MINILM_PATH", MODEL_ID),
    )
    v = normalize(np.column_stack(list(vec.values())))
    scores = v[:-1] @ v[-1]
    np.savez(cache, signature=key, scores=scores)
    return scores


def retrieval(clusters, refresh=False):
    tables, lab, _ = clusters
    bike = int(tables["coverage"].iloc[0]["Bicycle group"])
    sub = lab.loc[X[lab.index, C.classes_.tolist().index("TRANSPORTATION")] == 1]
    idx = sub.index
    cluster = (sub == bike).to_numpy()
    basic = names.loc[idx].str.contains(r"\bbicycles?\b").to_numpy()
    expanded = (
        names.loc[idx].str.contains(r"\b(?:bicycles?|(?:e[ -]?)?bikes?)\b").to_numpy()
    )
    y = Y[idx, list(H).index("FALLING")]
    assert (
        len(y),
        sum(y),
        sum(basic),
        sum(basic & y),
        sum(cluster | basic),
        sum((cluster | basic) & y),
    ) == (725, 160, 185, 126, 248, 139)
    query = "bicycle bicycles bike bikes e-bike ebike"
    documents = (
        text["product_name"].loc[idx]
        + " "
        + text["visual_product_description"].loc[idx]
    )
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    lexical = (tf.fit_transform(documents) @ tf.transform([query]).T).toarray().ravel()
    semantic = sbert_scores(idx, refresh)
    result = []
    detail = dict(
        id=d.recall_number.loc[idx],
        official_name=names.loc[idx],
        fall=y,
        basic=basic,
        expanded=expanded,
        cluster=cluster,
        tfidf=lexical,
        sbert=semantic,
    )

    def add(label, m, kind="natural"):
        tp = int(sum(y & m))
        k = int(sum(m))
        p = tp / k
        r = tp / y.sum()
        result.append(
            dict(
                method=label,
                scope=kind,
                read=k,
                falls=tp,
                precision=p,
                recall=r,
                f1=2 * p * r / (p + r),
                new_read=sum(~basic & m),
                new_falls=sum(~basic & m & y),
                lost_falls=sum(basic & ~m & y),
            )
        )
        detail[kind + "_" + label] = m

    for label, m in [
        ("Basic", basic),
        ("Expanded", expanded),
        ("Cluster", cluster),
        ("Basic + cluster", basic | cluster),
        ("Expanded + cluster", expanded | cluster),
    ]:
        add(label, m)
    # Break ties by official ID, never by the outcome.
    for label, score in [("TF-IDF", lexical), ("SBERT", semantic)]:
        for prefix, first in [
            ("", np.zeros_like(basic)),
            ("Basic + ", basic),
            ("Expanded + ", expanded),
        ]:
            ranking = np.lexsort(
                (d.recall_number.loc[idx].to_numpy(), -score, -first.astype(int))
            )
            m = np.zeros(len(y), bool)
            m[ranking[:248]] = True
            add(prefix + label, m, "budget248")
    save(result, "retrieval")
    save(detail, "retrieval_audit")
    save(
        [
            dict(
                cluster=bike,
                unread=sum(~basic),
                falls=sum(~basic & y),
                extra=sum(cluster & ~basic),
                expected=sum(cluster & ~basic) * sum(~basic & y) / sum(~basic),
                tail=hypergeom.sf(
                    sum(cluster & ~basic & y) - 1,
                    sum(~basic),
                    sum(~basic & y),
                    sum(cluster & ~basic),
                ),
                expanded_only=sum(expanded & ~basic),
                cluster_beyond_expanded=sum(cluster & ~expanded & y),
                tfidf_positive=sum(lexical > 0),
            )
        ],
        "retrieval_checks",
    )
    print(pd.DataFrame(result).to_string(index=False))


def retrieval_analysis(records, study, output, clusters):
    transport, bike_name = transportation_and_bicycle_masks(records, study)

    cluster_tables, memberships, coordinates = clusters
    write_table(output, "04_cluster_coverage", cluster_tables["coverage"])
    bike_cluster = int(cluster_tables["coverage"].iloc[0]["Bicycle group"])
    write_table(output, "04_cluster_selection", cluster_tables["search"].round(4))
    write_table(output, "04_cluster_examples", cluster_tables["examples"].round(3))
    indices = memberships.index.to_numpy()
    in_bike = memberships.to_numpy() == bike_cluster
    is_transport = transport[indices]
    is_fall = study.hazard_tags["FALLING"].to_numpy()[indices]
    is_keyword = bike_name[indices]

    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        xy = TSNE(
            n_components=2,
            init="pca",
            learning_rate="auto",
            perplexity=35,
            max_iter=1000,
            random_state=2026,
        ).fit_transform(coordinates)

    def fall_summary(mask):
        return {
            "公告数": int(mask.sum()),
            "跌落公告": int(is_fall[mask].sum()),
            "跌落占比": is_fall[mask].mean(),
        }

    samples = {
        "全体合格": np.ones(len(indices), dtype=bool),
        "自行车相关簇": in_bike,
        "交通运输・簇内": is_transport & in_bike,
        "交通运输・簇外": is_transport & ~in_bike,
    }
    rates_table = pd.DataFrame(
        {key: fall_summary(mask) for key, mask in samples.items()}
    ).T
    write_table(output, "04_cluster_fall_rates", rates_table.round(4))
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11, 4),
        gridspec_kw={"width_ratios": [1.25, 1]},
        layout="constrained",
    )
    for flag, color, label in [
        (False, "#c8d0d0", "Other clusters"),
        (True, "#245574", "Bicycle-related cluster"),
    ]:
        mask = in_bike == flag
        left.scatter(*xy[mask].T, s=6, c=color, linewidths=0, alpha=0.7, label=label)
    left.legend(frameon=False, markerscale=2, loc="lower left")
    left.set(title="A   Similarity of product descriptions", xticks=[], yticks=[])
    for i, (key, color) in enumerate(
        [("交通运输・簇内", "#245574"), ("交通运输・簇外", "#8ba49b")]
    ):
        row = rates_table.loc[key]
        right.barh(i, row["跌落占比"] * 100, color=color, height=0.45)
        right.text(
            row["跌落占比"] * 100 + 1,
            i,
            f"{row['跌落占比']:.1%}  ({int(row['跌落公告'])}/{int(row['公告数'])})",
            va="center",
        )
    right.set(
        yticks=[0, 1],
        yticklabels=["Inside cluster", "Outside cluster"],
        xlim=(0, 80),
        xlabel="Transportation notices with a fall label (%)",
        title="B   Within transportation recalls",
    )
    right.invert_yaxis()
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(
        output.parent / "figures" / "figure_7_transport.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    strategies = {
        "品名关键词": is_keyword,
        "自行车相关簇": in_bike,
        "两者都有": is_keyword & in_bike,
        "仅关键词": is_keyword & ~in_bike,
        "仅聚类": ~is_keyword & in_bike,
    }
    retrieval = pd.DataFrame(
        {key: fall_summary(is_transport & mask) for key, mask in strategies.items()}
    ).T
    retrieval["覆盖类内跌落公告"] = retrieval["跌落公告"] / is_fall[is_transport].sum()
    write_table(output, "04_keyword_comparison", retrieval.round(4))
    assert (
        retrieval.loc["两者都有", "跌落公告"] + retrieval.loc["仅聚类", "跌落公告"]
        == retrieval.loc["自行车相关簇", "跌落公告"]
    )


def design_cases(records, output):
    coverage, appearance_rules, failure_rules = discover_rules(records)
    write_table(
        output,
        "05_coverage",
        pd.DataFrame(
            [
                {
                    **coverage,
                    "Appearance-to-hazard candidate rules": len(appearance_rules),
                    "Appearance-to-recall candidate rules": len(failure_rules),
                }
            ]
        ),
    )
    checks = compare_case_rules(records)
    write_table(
        output,
        "05_case_rules",
        checks[
            [
                "Case",
                "Appearance",
                "Matched with term",
                "Notices with term",
                "Matched without term",
                "Notices without term",
                "With term",
                "Without term",
                "Lift in group",
            ]
        ].round(3),
    )

    cases = records.loc[
        records["recall_number"].isin(["20-018", "05-561"]),
        [
            "recall_number",
            "product_name",
            "recall_description",
            "official",
        ],
    ].copy()
    cases["CPSC source"] = cases.pop("official").map(lambda notice: notice["url"])
    with pd.option_context("display.max_colwidth", 115):
        write_table(output, "05_official_cases", cases)
