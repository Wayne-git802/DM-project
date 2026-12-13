"""Course analyses, Sections 4 and 5. Learn all predictive features within folds."""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from recall_project.association import category_hazard_rules, highlight_rules
from recall_project.classification import (
    _neighbor_scores,
    _predict_binary,
    _selection_key,
    model_table,
    top_labels,
)
from recall_project.data import load_audit
from shared import OUT, save, write_table


def audit_data(records, study, output):
    audit, links = load_audit()
    assert len(records) == audit["corrected_announcements"]
    assert int(links["official_number"].notna().sum()) == audit["mapped_rows"]

    counts = {
        "RECALL-MM rows": audit["raw_rows"],
        "Distinct source IDs": audit["raw_ids"],
        "Rows matched to a CPSC notice": audit["mapped_rows"],
        "Unresolved rows": audit["unresolved_rows"],
        "Settlement release": audit["officially_identified_non_recall_rows"],
        "Additional rows merged under the same official number": audit[
            "merged_source_rows"
        ],
        "Official notices": len(records),
        "Product categories": study.categories.shape[1],
        "Hazard labels": len(study.hazards),
    }
    write_table(output, "01_audit", pd.Series(counts, name="Count").to_frame())
    corrections = links.loc[
        links["source_recall_number"].isin([1177, 1412]),
        [
            "source_row",
            "source_recall_number",
            "official_number",
            "official_date",
        ],
    ]
    write_table(output, "01_reconciliation_examples", corrections)


def transportation_and_bicycle_masks(records, study):
    transport = study.category_tags["TRANSPORTATION"].to_numpy()
    official_name = records["official"].map(lambda row: row.get("product_name") or "")
    bike_name = official_name.str.contains(r"\bbicycles?\b", case=False).to_numpy()

    return transport, bike_name


def association_analysis(records, study, output):
    def passed_rules(rules):
        return rules.loc[
            rules["Hazard label"].ne("OTHER")
            & rules["Category share"].ge(0.20)
            & rules["Lift"].gt(1)
        ].copy()

    all_rules = category_hazard_rules(study.category_tags, study.hazard_tags)
    write_table(output, "02_candidate_rules", all_rules)
    screened = passed_rules(all_rules)
    representatives = highlight_rules(all_rules)
    rule_key = ["Product category", "Hazard label"]
    table = screened.merge(
        representatives[rule_key].assign(代表="是"), how="left", on=rule_key
    )
    table["代表"] = table["代表"].fillna("—")
    print(
        f"候选 {len(all_rules)} 条，达标 {len(screened)} 条，每类代表共 {len(representatives)} 条。"
    )
    write_table(
        output,
        "02_screened_rules",
        table.sort_values(["Product category", "Lift"], ascending=[True, False]).round(
            4
        ),
    )

    confidence_first = screened.sort_values(
        ["Category share", "Joint notices", "Hazard label"],
        ascending=[False, False, True],
    ).drop_duplicates("Product category")
    rankings = representatives[rule_key].merge(
        confidence_first[rule_key],
        on="Product category",
        suffixes=("_lift", "_confidence"),
    )
    different = rankings["Hazard label_lift"].ne(rankings["Hazard label_confidence"])
    print(f"两种排序首位相同的大类：{(~different).sum()}/{len(rankings)}")
    write_table(
        output,
        "02_rank_disagreement",
        screened.loc[
            screened["Product category"].isin(
                rankings.loc[different, "Product category"]
            ),
            rule_key + ["Joint notices", "Category share", "Overall share", "Lift"],
        ].round(4),
    )

    def check_locked_rules(discovery_rows, check_rows):
        rules = highlight_rules(
            category_hazard_rules(
                study.category_tags.iloc[discovery_rows],
                study.hazard_tags.iloc[discovery_rows],
            )
        )
        rows = []
        for _, rule in rules.iterrows():
            category, hazard = rule["Product category"], rule["Hazard label"]
            member = study.category_tags[category].iloc[check_rows]
            label = study.hazard_tags[hazard].iloc[check_rows]
            joint = int((member & label).sum())
            rate = joint / member.sum() if member.any() else np.nan
            rows.append(
                [
                    category,
                    hazard,
                    rule["Lift"],
                    joint,
                    int(member.sum()),
                    rate,
                    rate / label.mean() if label.any() else np.nan,
                ]
            )
        return pd.DataFrame(
            rows,
            columns=rule_key
            + [
                "发现集提升度",
                "核对集共现数",
                "核对集类别数",
                "核对集置信度",
                "核对集提升度",
            ],
        )

    fold_checks = pd.concat(
        [
            check_locked_rules(fit, held).assign(fold=i)
            for i, (fit, held) in enumerate(study.splits(study.rows, 5), 1)
        ]
    )
    write_table(
        output,
        "02_five_folds",
        fold_checks.groupby(rule_key).agg(
            选中轮数=("fold", "nunique"),
            留出提升度大于一=("核对集提升度", lambda x: x.gt(1).sum()),
        ),
    )
    early = study.rows[study.years <= 2018]
    late = study.rows[study.years >= 2019]
    period = check_locked_rules(early, late)
    print(
        f"发现集 {len(early)}，核对集 {len(late)}；后期仍正向 {period['核对集提升度'].gt(1).sum()}/{len(period)}。"
    )
    write_table(output, "02_periods", period.round(3))

    transport, bike_name = transportation_and_bicycle_masks(records, study)
    hazard_names = study.hazard_tags.columns
    global_rate = study.labels.mean(axis=0)

    def subgroup_rules(mask):
        joint = study.labels[mask].sum(axis=0)
        share = joint / mask.sum()
        frame = pd.DataFrame(
            {
                "Hazard label": hazard_names,
                "Joint notices": joint,
                "N": mask.sum(),
                "Category share": share,
                "Lift": share / global_rate,
            }
        )
        return passed_rules(frame.loc[frame["Joint notices"].ge(30)]).sort_values(
            "Lift", ascending=False
        )

    groups = {
        "全部交通运输": transport,
        "品名含自行车": transport & bike_name,
        "排除自行车": transport & ~bike_name,
    }
    subgroups = pd.concat(
        [subgroup_rules(mask).assign(样本=name) for name, mask in groups.items()]
    )
    write_table(output, "02_bicycle_subgroups", subgroups)

    transport_labels = study.labels[transport].astype(int)
    rng = np.random.default_rng(2026)
    removed = int((transport & bike_name).sum())
    remaining = len(transport_labels) - removed
    total = transport_labels.sum(axis=0)
    joint_trials = np.stack(
        [
            total
            - transport_labels[
                rng.choice(len(transport_labels), removed, replace=False)
            ].sum(axis=0)
            for _ in range(10_000)
        ]
    )
    rates = joint_trials / remaining
    admitted = (
        (joint_trials >= 30)
        & (rates >= 0.20)
        & (rates > global_rate)
        & (hazard_names.to_numpy() != "OTHER")
    )
    original = hazard_names.isin(subgroup_rules(transport)["Hazard label"])
    unchanged = np.all(admitted == original, axis=1).sum()
    print(f"随机移除后保持原达标规则的轮数：{unchanged:,}/{len(rates):,}")
    save([dict(trials=len(rates), preserved=unchanged)], "rule_retention")
    summary = pd.DataFrame(
        np.quantile(rates, [0.025, 0.975], axis=0).T,
        index=hazard_names,
        columns=["随机移除 2.5% 分位", "随机移除 97.5% 分位"],
    )
    summary["定向移除自行车"] = study.labels[transport & ~bike_name].mean(axis=0)
    write_table(
        output, "02_random_removal", (100 * summary.loc[["FALLING", "FIRE"]]).round(2)
    )


def classroom(study, records):
    """Use the same outer groups for every model, with inner validation for kNN."""
    gold = study.labels
    seen = np.zeros(len(gold), int)
    predictions = {
        k: np.zeros_like(gold) for k in ["Global", "Category", "Gini", "kNN"]
    }
    counts = np.zeros(4, int)
    choices = []
    for f, (train, test) in enumerate(study.splits(study.rows, 5), 1):
        print("Baseline fold", f, flush=True)
        inner, valid = next(study.splits(train, 4))
        features = study._features(inner, valid)["+ Visual description"]
        k = max(
            (7, 21, 51),
            key=lambda n: _selection_key(
                gold[valid], _neighbor_scores(features, gold[inner], n)
            ),
        )
        pair = study._features(train, test)
        prior = study._category_scores(train, test)
        order = np.argsort(-prior, axis=1, kind="stable")
        apriori, _ = study._apriori_check(train, test, order[:, 0])
        counts[0] += gold[test, apriori].sum()
        for size in (1, 2, 3):
            counts[size] += (
                np.take_along_axis(gold[test], order[:, :size], 1).any(1).sum()
            )
        scores = {
            "Global": np.broadcast_to(gold[train].mean(0), prior.shape),
            "Category": prior,
            "Gini": _predict_binary(
                DecisionTreeClassifier(
                    max_depth=5, min_samples_leaf=20, random_state=2026
                ),
                pair["Tree features"],
                gold[train],
            ),
            "kNN": _neighbor_scores(pair["+ Visual description"], gold[train], k),
        }
        for name, v in scores.items():
            predictions[name][test] = top_labels(v)
        seen[test] += 1
        choices.append(dict(fold=f, train=len(train), test=len(test), neighbors=k))
    assert np.all(seen == 1)
    save(choices, "baseline_folds")
    save(
        dict(
            method=["Apriori", "Category", "Category", "Category"],
            K=[1, 1, 2, 3],
            hits=counts,
            hit_rate=counts / len(gold),
        ),
        "baseline_budget",
    )
    write_table(OUT, "baseline_models", model_table(gold, predictions))
