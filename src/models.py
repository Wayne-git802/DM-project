"""Matched classifiers, ablations and the nested ensemble study."""

import numpy as np
import pandas as pd

from recall_project.classification import (
    CATEGORY,
    FIXED_VOTE,
    GINI,
    RANK_STACK,
    STACK_THREE,
    STACK_TWO,
    TUNED_VOTE,
    label_recovery,
    model_table,
    paired_changes,
)
from shared import write_table


def prediction_analysis(records, study, output):
    from recall_project.classification import top_labels

    result = study.grouped_evaluation()
    predictions = result["predictions"]
    global_predictions = np.zeros_like(study.labels)
    for fit, held in study.splits(study.rows, 5):
        global_predictions[held] = top_labels(
            np.broadcast_to(
                study.labels[fit].mean(axis=0), (len(held), len(study.hazards))
            )
        )
    primary_models = {
        "全局频率": global_predictions,
        **{
            name: predictions[name]
            for name in (
                CATEGORY,
                GINI,
                "kNN",
                "Logistic regression",
                "XGBoost",
                FIXED_VOTE,
            )
        },
    }
    write_table(
        output,
        "03_grouped_predictions",
        model_table(study.labels, primary_models).round(4),
    )
    write_table(output, "03_fold_settings", result["fold_settings"].round(2))

    ranking = result["category_ranking"]
    budgets = pd.Series(
        {
            k: int(
                np.take_along_axis(study.labels, ranking[:, :k], axis=1)
                .any(axis=1)
                .sum()
            )
            for k in (1, 2, 3)
        },
        name="命中公告",
    )
    write_table(
        output,
        "03_label_budget",
        pd.concat([budgets, budgets.diff().rename("比少一项新增命中")], axis=1),
    )
    print(
        "单项 Apriori 命中",
        int(study.labels[study.rows, result["apriori_top_one"]].sum()),
    )
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    visual_pred = np.zeros_like(study.labels)
    for fit, held in study.splits(study.rows, 5):
        encoder = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32
        )
        appearance = study.text["visual_product_description"]
        x_fit = sparse.hstack(
            [study.categories[fit], encoder.fit_transform(appearance.iloc[fit])],
            format="csr",
        )
        x_held = sparse.hstack(
            [study.categories[held], encoder.transform(appearance.iloc[held])],
            format="csr",
        )
        learner = OneVsRestClassifier(
            LogisticRegression(C=2, max_iter=500, solver="liblinear")
        )
        visual_pred[held] = top_labels(
            learner.fit(x_fit, study.labels[fit]).predict_proba(x_held)
        )
    inputs = result["inputs"]
    field_comparison = {
        "仅大类": inputs["Product category"],
        "大类＋品名": inputs["+ Product name"],
        "大类＋外观": visual_pred,
        "大类＋品名＋外观": inputs["+ Visual description"],
    }
    write_table(
        output,
        "03_input_ablation",
        model_table(study.labels, field_comparison).round(4),
    )

    actual = study.labels
    lr_hits = (predictions["Logistic regression"] & actual).any(axis=1)
    vote_hits = (predictions[FIXED_VOTE] & actual).any(axis=1)
    write_table(
        output,
        "03_paired_hits",
        pd.crosstab(
            pd.Series(lr_hits, name="逻辑回归命中"),
            pd.Series(vote_hits, name="软投票命中"),
        ),
    )
    tern = records.loc[records["recall_number"].eq("13-231")].iloc[0]
    write_table(
        output,
        "03_tern_case",
        pd.DataFrame(
            [
                {
                    "公告": tern.recall_number,
                    "两项提示": ", ".join(
                        study.hazards[predictions[FIXED_VOTE][tern.name]]
                    ),
                    "参考标签": ", ".join(tern.hazard_classification),
                    "官方失效描述": tern.official["hazard_description"],
                    "原公告": tern.official["url"],
                }
            ]
        ),
    )

    return predictions


def ensemble_analysis(study, predictions, output):
    later, time_result = study.chronological_evaluation()
    earlier = study.rows[study.years < 2019]
    print(
        "早期公告、剔除共享组的早期公告、后期测试公告：",
        len(earlier),
        int((~np.isin(study.groups[earlier], study.groups[later])).sum()),
        len(later),
    )
    ensemble_order = [
        "Logistic regression",
        "XGBoost",
        "kNN",
        FIXED_VOTE,
        TUNED_VOTE,
        STACK_TWO,
        STACK_THREE,
        RANK_STACK,
    ]
    pooled = model_table(study.labels, predictions).loc[ensemble_order]
    time_table = model_table(study.labels[later], time_result.predictions).loc[
        ensemble_order
    ]
    write_table(
        output,
        "B_ensemble_scores",
        pd.concat({"分组五折": pooled, "跨期测试": time_table}, axis=1).round(4),
    )
    write_table(output, "B_time_settings", pd.DataFrame([time_result.settings]))
    write_table(
        output,
        "B_fivefold_changes",
        paired_changes(study, study.rows, predictions).round(2),
    )
    write_table(
        output,
        "B_time_changes",
        paired_changes(study, later, time_result.predictions).round(2),
    )
    write_table(
        output,
        "B_label_recovery",
        label_recovery(study.hazards, study.labels, predictions)[
            ["Reference labels", FIXED_VOTE, STACK_THREE, RANK_STACK]
        ],
    )
