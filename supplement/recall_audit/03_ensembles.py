"""Exported from Xuan Yiguo’s supplied analysis. Run via supplement/run_original.py."""
from IPython.display import display
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRanker

SEED = 2026
BASE_MODELS = ("Logistic regression", "XGBoost", "kNN")
BASE_SETTINGS = {
    "Logistic regression": (0.5, 2.0),
    "XGBoost": (3, 5),
    "kNN": (7, 21, 51),
}
FIXED_VOTE = "Soft vote 75/25"
TUNED_VOTE = "Tuned global vote"
STACK_TWO = "Hazard-wise stack (2)"
STACK_THREE = "Hazard-wise stack (3)"
RANK_STACK = "Ranking stack"

project = next(
    (path for path in (Path.cwd(), *Path.cwd().parents)
     if (path / "recall_audit/scripts/project_data.py").is_file()
     or (path / "DM-project/recall_audit/scripts/project_data.py").is_file()),
    None,
)
if project is None:
    raise FileNotFoundError("Open this notebook from DM-project or recall_audit.")
if (project / "DM-project/recall_audit/scripts/project_data.py").is_file():
    project = project / "DM-project"
sys.path.insert(0, str(project / "recall_audit/scripts"))

from product_features import announcement_groups, product_text_variants
from project_data import load_notices

records = pd.DataFrame(load_notices())
category_encoder = MultiLabelBinarizer()
hazard_encoder = MultiLabelBinarizer()
categories = category_encoder.fit_transform(records["product_classification"]).astype(np.float32)
labels = hazard_encoder.fit_transform(records["hazard_classification"]).astype(bool)
hazards = hazard_encoder.classes_
groups = announcement_groups(records).to_numpy()
years = pd.to_datetime(records["recall_date"]).dt.year.to_numpy()
text = {column: values.map(" ".join) for column, values in product_text_variants(records).items()}
text_available = np.column_stack([values.ne("").to_numpy() for values in text.values()])
all_rows = np.arange(len(records))
assert labels.any(axis=1).all()

print(f"{len(records):,} notices, {len(hazards)} hazard labels, {len(np.unique(groups)):,} product groups")
print(", ".join(f"{name} {version(name)}" for name in ("scikit-learn", "xgboost", "numpy", "pandas")))

def grouped_splits(rows, n_splits):
    reference = labels[rows]
    # A multilabel notice is stratified by its rarest reference label.
    stratum = np.where(reference, reference.sum(axis=0), np.inf).argmin(axis=1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for fit, held in splitter.split(rows, stratum, groups[rows]):
        fitted, withheld = rows[fit], rows[held]
        assert not np.intersect1d(groups[fitted], groups[withheld]).size
        yield fitted, withheld


def top_two(scores):
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    chosen = np.zeros(scores.shape, dtype=bool)
    chosen[np.arange(len(scores))[:, None], indices] = True
    return chosen


def metrics(actual, chosen):
    matched = actual & chosen
    hits = int(matched.any(axis=1).sum())
    return {
        "Notices": len(actual),
        "Hits": hits,
        "Hit@2": hits / len(actual),
        "micro-F1": float(2 * matched.sum() / (actual.sum() + chosen.sum())),
        "macro-F1": float(f1_score(actual, chosen, average="macro", zero_division=0)),
    }


def selection_key(actual, scores):
    result = metrics(actual, top_two(scores))
    return result["micro-F1"], result["macro-F1"]


def feature_pairs(fit, query):
    def tfidf(column, analyzer, ngrams):
        encoder = TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngrams, min_df=2,
            sublinear_tf=True, dtype=np.float32,
        )
        return encoder.fit_transform(text[column].iloc[fit]), encoder.transform(text[column].iloc[query])

    name_words = tfidf("product_name", "word", (1, 2))
    name_chars = tfidf("product_name", "char_wb", (3, 4))
    appearance = tfidf("visual_product_description", "word", (1, 2))
    names = tuple(sparse.hstack(parts, format="csr") for parts in zip(name_words, name_chars))
    category = (categories[fit], categories[query])
    sparse_features = tuple(
        sparse.hstack(parts, format="csr") for parts in zip(category, names, appearance)
    )

    def reduce(pair):
        pca = PCA(n_components=32, svd_solver="arpack", random_state=SEED)
        return pca.fit_transform(pair[0]), pca.transform(pair[1])

    tree_features = tuple(
        np.column_stack(parts) for parts in zip(category, reduce(names), reduce(appearance))
    )
    return sparse_features, tree_features


def neighbor_scores(x_fit, x_query, actual, k):
    neighbors = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=4)
    neighbors.fit(x_fit)
    distance, indices = neighbors.kneighbors(x_query)
    weights = np.maximum(1 - distance, 0)
    votes = actual[indices]
    weighted = (votes * weights[:, :, None]).sum(axis=1)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weighted, total, out=votes.mean(axis=1), where=total > 0)


def fit_base_candidates(fit, query, settings):
    text_features, tree_features = feature_pairs(fit, query)
    actual = labels[fit]
    results = {}
    for c in settings["Logistic regression"]:
        model = OneVsRestClassifier(LogisticRegression(C=c, max_iter=500, solver="liblinear"))
        results["Logistic regression", c] = model.fit(text_features[0], actual).predict_proba(text_features[1])
    for depth in settings["XGBoost"]:
        model = OneVsRestClassifier(XGBClassifier(
            max_depth=depth, n_estimators=100, tree_method="hist", learning_rate=0.10,
            subsample=0.85, colsample_bytree=0.85, n_jobs=4, random_state=SEED,
            eval_metric="logloss",
        ))
        results["XGBoost", depth] = model.fit(tree_features[0], actual).predict_proba(tree_features[1])
    for k in settings["kNN"]:
        results["kNN", k] = neighbor_scores(*text_features, actual, k)
    return results


def choose_base(fit, validation):
    candidate_scores = fit_base_candidates(fit, validation, BASE_SETTINGS)
    return {
        name: max(
            options,
            key=lambda setting: selection_key(labels[validation], candidate_scores[name, setting]),
        )
        for name, options in BASE_SETTINGS.items()
    }


def base_scores(fit, query, chosen):
    scores = fit_base_candidates(fit, query, {name: (setting,) for name, setting in chosen.items()})
    return np.stack([scores[name, chosen[name]] for name in BASE_MODELS], axis=2)

def vote(scores, weight):
    return (1 - weight) * scores[:, :, 0] + weight * scores[:, :, 1]


def logistic_stack(fit_scores, target, query_scores):
    combined = np.empty(query_scores.shape[:2], dtype=float)
    coefficients = np.full((len(hazards), fit_scores.shape[2]), np.nan)
    for col, actual in enumerate(target.T):
        if actual.all() or not actual.any():
            combined[:, col] = actual.mean()
            continue
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.2, solver="lbfgs", max_iter=500),
        )
        model.fit(fit_scores[:, col, :], actual)
        combined[:, col] = model.predict_proba(query_scores[:, col, :])[:, 1]
        coefficients[col] = model[-1].coef_[0]
    return combined, coefficients


def ranking_inputs(scores, rows):
    n_notices, n_hazards, n_models = scores.shape
    ranks = (rankdata(-scores, axis=1, method="average") - 1) / (n_hazards - 1)
    gaps = scores.max(axis=1, keepdims=True) - scores
    per_model = [values.reshape(-1, n_models) for values in (scores, ranks, gaps)]
    label_identity = np.tile(np.eye(n_hazards, dtype=np.float32), (n_notices, 1))
    per_notice = np.column_stack((categories[rows], text_available[rows]))
    context = np.repeat(per_notice, n_hazards, axis=0)
    return np.column_stack((*per_model, label_identity, context)).astype(np.float32)


def rank_stack(train_scores, train_rows, query_scores, query_rows):
    model = XGBRanker(
        objective="rank:ndcg", eval_metric="ndcg@2",
        lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=2,
        n_estimators=140, max_depth=3, learning_rate=0.05, min_child_weight=10,
        reg_lambda=4, subsample=0.85, colsample_bytree=0.9,
        tree_method="hist", n_jobs=4, random_state=SEED,
    )
    sizes = np.full(len(train_rows), len(hazards), dtype=np.uint32)
    model.fit(ranking_inputs(train_scores, train_rows), labels[train_rows].ravel(), group=sizes)
    return model.predict(ranking_inputs(query_scores, query_rows)).reshape(len(query_rows), len(hazards))


def evaluate_partition(fit, test, tuning_split=None):
    assert not np.intersect1d(groups[fit], groups[test]).size
    position = pd.Series(np.arange(len(fit)), index=fit)
    out_of_fold = np.full((len(fit), len(hazards), len(BASE_MODELS)), np.nan)
    inner_splits = list(grouped_splits(fit, 4))
    for inner_fit, inner_test in inner_splits:
        tune_fit, tune_validation = next(grouped_splits(inner_fit, 3))
        chosen = choose_base(tune_fit, tune_validation)
        out_of_fold[position.loc[inner_test].to_numpy()] = base_scores(inner_fit, inner_test, chosen)
    assert np.isfinite(out_of_fold).all()

    final_fit, final_validation = tuning_split if tuning_split is not None else inner_splits[0]
    chosen = choose_base(final_fit, final_validation)
    query = base_scores(fit, test, chosen)
    weight = max(
        np.linspace(0, 1, 21),
        key=lambda w: (*selection_key(labels[fit], vote(out_of_fold, w)), -abs(w - 0.25)),
    )
    scores = {name: query[:, :, i] for i, name in enumerate(BASE_MODELS)}
    scores[FIXED_VOTE] = vote(query, 0.25)
    scores[TUNED_VOTE] = vote(query, weight)
    scores[STACK_TWO], _ = logistic_stack(out_of_fold[:, :, :2], labels[fit], query[:, :, :2])
    scores[STACK_THREE], coefficients = logistic_stack(out_of_fold, labels[fit], query)
    scores[RANK_STACK] = rank_stack(out_of_fold, fit, query, test)

    predictions = {name: top_two(value) for name, value in scores.items()}
    assert all((chosen.sum(axis=1) == 2).all() for chosen in predictions.values())
    return predictions, {"Tuned XGBoost share": float(weight), **chosen}, coefficients

grouped_predictions = {}
grouped_coefficients = []
fold_settings = []
fold_results = []
seen = np.zeros(len(records), dtype=int)

with threadpool_limits(limits=1, user_api="blas"):
    for fold, (fit_rows, test_rows) in enumerate(grouped_splits(all_rows, 5), start=1):
        fold_predictions, settings, coefficients = evaluate_partition(fit_rows, test_rows)
        seen[test_rows] += 1
        grouped_coefficients.append(coefficients)
        fold_settings.append({"Fold": fold, "Test notices": len(test_rows), **settings})
        for model, predicted in fold_predictions.items():
            grouped_predictions.setdefault(model, np.zeros_like(labels))[test_rows] = predicted
            fold_results.append({"Fold": fold, "Model": model, **metrics(labels[test_rows], predicted)})
        print(f"Completed grouped fold {fold} of 5 ({len(test_rows):,} notices).", flush=True)

assert (seen == 1).all()
grouped_summary = pd.DataFrame.from_dict({
    model: metrics(labels, predicted) for model, predicted in grouped_predictions.items()
}, orient="index")
display(grouped_summary.round(4))
display(pd.DataFrame(fold_settings).round(3))

fold_hit = pd.DataFrame(fold_results).pivot(index="Model", columns="Fold", values="Hit@2")
fold_delta = fold_hit.sub(fold_hit.loc[FIXED_VOTE], axis=1).mul(100)
print("Change in Hit@2 from the 75/25 vote, by fold (percentage points)")
display(fold_delta.loc[[TUNED_VOTE, STACK_TWO, STACK_THREE, RANK_STACK]].round(2))

later_rows = np.flatnonzero(years >= 2019)
history = np.flatnonzero(years < 2019)
history_fit = history[~np.isin(groups[history], groups[later_rows])]
tune_validation = history_fit[years[history_fit] >= 2014]
tune_fit = history_fit[
    (years[history_fit] < 2014) & ~np.isin(groups[history_fit], groups[tune_validation])
]
print(
    f"Time check: {len(history_fit):,} earlier training notices, {len(later_rows):,} later test notices. "
    f"Purged {len(history) - len(history_fit):,} earlier notices to keep product groups separate.",
    flush=True,
)
with threadpool_limits(limits=1, user_api="blas"):
    time_predictions, time_settings, time_coefficients = evaluate_partition(
        history_fit, later_rows, tuning_split=(tune_fit, tune_validation),
    )
time_summary = pd.DataFrame.from_dict({
    model: metrics(labels[later_rows], predicted) for model, predicted in time_predictions.items()
}, orient="index")
display(time_summary.round(4))
display(pd.DataFrame([time_settings]).round(3))

alternatives = (TUNED_VOTE, STACK_TWO, STACK_THREE, RANK_STACK)


def paired_differences(rows, predictions, repetitions=2000):
    actual = labels[rows]
    hit_flags = {model: (actual & choice).any(axis=1) for model, choice in predictions.items()}
    _, inverse = np.unique(groups[rows], return_inverse=True)
    sizes = np.bincount(inverse)
    pairs = [(baseline, model) for baseline in (FIXED_VOTE, BASE_MODELS[0]) for model in alternatives]
    deltas = np.column_stack([
        hit_flags[model].astype(int) - hit_flags[baseline] for baseline, model in pairs
    ])
    by_group = np.column_stack([
        np.bincount(inverse, weights=changes) for changes in deltas.T
    ])
    rng = np.random.default_rng(SEED)
    replicates = []
    for start in range(0, repetitions, 100):
        count = min(100, repetitions - start)
        sample = rng.integers(len(sizes), size=(count, len(sizes)))
        replicates.append(by_group[sample].sum(axis=1) / sizes[sample].sum(axis=1)[:, None])
    lower, upper = np.quantile(np.vstack(replicates), [0.025, 0.975], axis=0)
    return pd.DataFrame([
        {
            "Reference": baseline, "Alternative": model,
            "New matches": int((deltas[:, i] == 1).sum()),
            "Lost matches": int((deltas[:, i] == -1).sum()),
            "Hit@2 change (pp)": 100 * deltas[:, i].mean(),
            "95% low (pp)": 100 * lower[i], "95% high (pp)": 100 * upper[i],
        }
        for i, (baseline, model) in enumerate(pairs)
    ])


grouped_deltas = paired_differences(all_rows, grouped_predictions)
time_deltas = paired_differences(later_rows, time_predictions)
print("Grouped five-fold test")
display(grouped_deltas.round(2))
print("2019–2024 test")
display(time_deltas.round(2))

def label_comparison(rows, predictions):
    actual = labels[rows]
    scores = {
        model: (actual & predictions[model]).sum(axis=0)
        for model in (FIXED_VOTE, STACK_THREE, RANK_STACK)
    }
    result = pd.DataFrame({"Reference labels": actual.sum(axis=0), **scores}, index=hazards)
    for model in (STACK_THREE, RANK_STACK):
        result[f"{model} Δ from 75/25"] = result[model] - result[FIXED_VOTE]
    return result.sort_values("Reference labels", ascending=False)


grouped_by_label = label_comparison(all_rows, grouped_predictions)
time_by_label = label_comparison(later_rows, time_predictions)
print("Reference label recoveries, grouped five-fold test")
display(grouped_by_label)
print("Reference label recoveries, 2019–2024 test")
display(time_by_label)

coefficients = pd.concat(
    {
        "Grouped CV mean": pd.DataFrame(
            np.nanmean(grouped_coefficients, axis=0), index=hazards, columns=BASE_MODELS
        ),
        "Pre-2019 fit": pd.DataFrame(time_coefficients, index=hazards, columns=BASE_MODELS),
    },
    axis=1,
)
print("Three-model stack coefficients on standardized scores")
display(coefficients.round(3))
