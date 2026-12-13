"""Exported from Xuan Yiguo’s supplied analysis. Run via supplement/run_original.py."""
from IPython.display import display
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 2026
project_dir = next((
    base for base in (Path.cwd(), Path.cwd().parent, Path.cwd() / "DM-project")
    if (base / "recall_audit/scripts/project_data.py").is_file()
), None)
if project_dir is None:
    raise FileNotFoundError("Start the notebook from the project, recall_audit, or their parent directory.")
sys.path.insert(0, str(project_dir / "recall_audit/scripts"))
from association_rules import category_hazard_rules, highlight_rules
from product_features import announcement_groups, product_text_variants
from project_data import load_notices

records = pd.DataFrame(load_notices())
assert records["recall_number"].is_unique
dates = pd.to_datetime(records["recall_date"])
year = dates.dt.year
train = np.flatnonzero(year.between(2000, 2013))
validate = np.flatnonzero(year.between(2014, 2018))
history = np.flatnonzero(year.between(2000, 2018))
test = np.flatnonzero(year.between(2019, 2024))
assert len(np.unique(np.r_[train, validate, test])) == len(records)
category_encoder = MultiLabelBinarizer()
hazard_encoder = MultiLabelBinarizer()
categories = category_encoder.fit_transform(records["product_classification"]).astype(bool)
labels = hazard_encoder.fit_transform(records["hazard_classification"]).astype(bool)
category_names = list(category_encoder.classes_)
hazards = list(hazard_encoder.classes_)

fields = product_text_variants(records)
text = {column: series.map(" ".join) for column, series in fields.items()}
appearance = text["visual_product_description"]
coverage = pd.DataFrame([
    {"Period": part, "Notices": len(ids),
     "Usable product name": int(text["product_name"].iloc[ids].ne("").sum()),
     "Usable visual description": int(appearance.iloc[ids].ne("").sum()),
     "Multiple hazard labels": int((labels[ids].sum(axis=1) > 1).sum())}
    for part, ids in [("Fit 2000–2013", train), ("Validation 2014–2018", validate), ("Test 2019–2024", test)]
])
display(coverage)

def make_features(fit_rows, query_rows, reduce_text=True):
    def design(x):
        return x[fit_rows], x[query_rows]

    category = design(categories.astype(np.float32))

    def tfidf(column, analyzer, ngram_range):
        model = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, min_df=2,
                                sublinear_tf=True, dtype=np.float32)
        return model.fit_transform(text[column].iloc[fit_rows]), model.transform(text[column].iloc[query_rows])

    name_word = tfidf("product_name", "word", (1, 2))
    name_char = tfidf("product_name", "char_wb", (3, 4))
    visual_word = tfidf("visual_product_description", "word", (1, 2))

    def combine(*pairs, dense=False):
        if dense:
            return tuple(np.column_stack(part) for part in zip(*pairs))
        return tuple(sparse.hstack(part, format="csr") for part in zip(*pairs))

    name_terms = combine(name_word, name_char)
    text_terms = combine(name_terms, visual_word)
    pairs = {
        "TF-IDF product name": combine(category, name_terms),
        "TF-IDF product name + appearance": combine(category, text_terms),
        "TF-IDF without product category": text_terms,
    }

    if reduce_text:
        def project(pair):
            model = PCA(n_components=32, svd_solver="arpack", random_state=SEED)
            return model.fit_transform(pair[0]), model.transform(pair[1])

        name_pca = project(name_terms)
        visual_pca = project(visual_word)
        text_pca = combine(name_pca, visual_pca, dense=True)
        pairs.update({
            "PCA product name": combine(category, name_pca, dense=True),
            "PCA product name + appearance": combine(category, text_pca, dense=True),
            "PCA text": text_pca,
        })
    return pairs


def prior_scores(fit_cat, fit_y, query_cat):
    num = fit_cat.astype(np.float64).T @ fit_y
    denom = fit_cat.sum(axis=0)
    global_rate = fit_y.mean(axis=0)
    rate = np.divide(num, denom[:, None], out=np.broadcast_to(global_rate, num.shape).copy(),
                     where=denom[:, None] > 0)
    counts = query_cat.sum(axis=1, keepdims=True)
    scores = np.divide(query_cat @ rate, counts,
                       out=np.broadcast_to(global_rate, (len(query_cat), len(global_rate))).copy(),
                       where=counts > 0)
    return scores, rate


def top_two(scores):
    winners = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    result = np.zeros(scores.shape, dtype=bool)
    result[np.arange(len(scores))[:, None], winners] = True
    return result


def score_metrics(actual, predicted):
    matched = (actual & predicted).sum(axis=1)
    return {
        "Hits": int((matched > 0).sum()),
        "Hit@2": (matched > 0).mean(),
        "micro-F1": 2 * matched.sum() / (actual.sum() + predicted.sum()),
        "macro-F1": f1_score(actual, predicted, average="macro", zero_division=0),
    }

def predict_estimator(estimator, x_fit, y_fit, x_query, margin=False):
    model = OneVsRestClassifier(estimator)
    model.fit(x_fit, y_fit)
    return model.decision_function(x_query) if margin else model.predict_proba(x_query)


def learner(kind, pair, y_fit, option):
    x_fit, x_query = pair
    if kind == "Logistic regression":
        return predict_estimator(LogisticRegression(C=option, max_iter=500, solver="liblinear"),
                                 x_fit, y_fit, x_query)
    if kind == "Linear SVM":
        return predict_estimator(LinearSVC(C=option, random_state=SEED),
                                 x_fit, y_fit, x_query, margin=True)
    if kind == "Bernoulli naive Bayes":
        return predict_estimator(BernoulliNB(alpha=option), x_fit, y_fit, x_query)
    if kind == "Decision tree":
        return predict_estimator(DecisionTreeClassifier(max_depth=option, min_samples_leaf=20, random_state=SEED),
                                 x_fit, y_fit, x_query)
    if kind == "XGBoost":
        depth, rounds = option
        return predict_estimator(XGBClassifier(max_depth=depth, n_estimators=rounds, tree_method="hist",
                                                learning_rate=0.10, subsample=0.85, colsample_bytree=0.85,
                                                n_jobs=4, random_state=SEED, eval_metric="logloss"),
                                 x_fit, y_fit, x_query)
    if kind == "kNN":
        # Ask for a fixed number of neighbours and average their hazard labels.
        model = NearestNeighbors(n_neighbors=option, metric="cosine", algorithm="brute", n_jobs=4).fit(x_fit)
        distance, neighbors = model.kneighbors(x_query)
        weights = np.maximum(1 - distance, 0)
        weighted = (y_fit[neighbors] * weights[:, :, None]).sum(axis=1)
        denominator = weights.sum(axis=1, keepdims=True)
        return np.divide(weighted, denominator, out=y_fit[neighbors].mean(axis=1), where=denominator > 0)
    raise ValueError(kind)


def category_experts(pairs, fit_rows, query_rows):
    x_fit, x_query = pairs["TF-IDF without product category"]
    y_fit = labels[fit_rows]
    shared = learner("Logistic regression", (x_fit, x_query), y_fit, 1.0)
    per_class = np.broadcast_to(shared, (len(category_names), *shared.shape)).copy()
    for c in range(len(category_names)):
        use = categories[fit_rows, c]
        if use.sum() < 75:
            continue
        positive = y_fit[use].sum(axis=0)
        target = (positive >= 5) & ((use.sum() - positive) >= 5)
        if target.sum() < 2:
            continue
        per_class[c][:, target] = learner("Logistic regression", (x_fit[use], x_query), y_fit[use][:, target], 0.75)

    route_known = categories[query_rows].astype(float)
    route_known /= route_known.sum(axis=1, keepdims=True)
    routed_known = np.einsum("qc,cqh->qh", route_known, per_class)

    # Predict a class from product text only when the class is withheld.
    x_fit_tree, x_query_tree = pairs["PCA text"]
    single = categories[fit_rows].sum(axis=1) == 1
    tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=15, random_state=SEED)
    tree.fit(x_fit_tree[single], categories[fit_rows][single].argmax(axis=1))
    assigned = tree.predict(x_query_tree)
    routed_tree = per_class[assigned, np.arange(len(query_rows))]
    valid_route = categories[query_rows, assigned].mean()
    return shared, routed_known, routed_tree, valid_route

from sklearn.model_selection import StratifiedGroupKFold

groups = announcement_groups(records).to_numpy()
label_counts = labels.sum(axis=0)
assert labels.any(axis=1).all()
stratum = np.where(labels, label_counts, np.inf).argmin(axis=1)
all_rows = np.arange(len(records))

linear_settings = (0.5, 2.0)
boost_settings = ((3, 100), (5, 100))
neighbor_settings = (7, 21, 51)
vote_weights = (0.25, 0.5, 0.75)


def grouped_splits(rows, n_splits):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for fitted, withheld in splitter.split(rows, stratum[rows], groups[rows]):
        fit_rows, query_rows = rows[fitted], rows[withheld]
        assert not set(groups[fit_rows]).intersection(groups[query_rows])
        yield fit_rows, query_rows


def cv_fit_options(fit_rows, query_rows, linear, boost, neighbors):
    pairs = make_features(fit_rows, query_rows)
    fit_y = labels[fit_rows]
    linear_scores = {
        c: learner("Logistic regression", pairs["TF-IDF product name + appearance"], fit_y, c)
        for c in linear
    }
    boost_scores = {
        setting: learner("XGBoost", pairs["PCA product name + appearance"], fit_y, setting)
        for setting in boost
    }
    neighbor_scores = {
        count: learner("kNN", pairs["TF-IDF product name + appearance"], fit_y, count)
        for count in neighbors
    }
    return pairs, linear_scores, boost_scores, neighbor_scores


def choose_by_validation(predictions, truth):
    def ranking(key):
        metrics = score_metrics(truth, predictions[key])
        return metrics["micro-F1"], metrics["macro-F1"]

    return max(predictions, key=ranking)


fold_metrics, fold_settings = [], []
oof = {}
seen = np.zeros(len(records), dtype=int)
for fold, (outer_fit, outer_test) in enumerate(grouped_splits(all_rows, 5), start=1):
    inner_fit, inner_valid = next(grouped_splits(outer_fit, 4))
    truth = labels[inner_valid]
    _, lr_candidates, xgb_candidates, neighbor_candidates = cv_fit_options(
        inner_fit, inner_valid, linear_settings, boost_settings, neighbor_settings,
    )
    lr_choice = choose_by_validation({c: top_two(s) for c, s in lr_candidates.items()}, truth)
    xgb_choice = choose_by_validation({p: top_two(s) for p, s in xgb_candidates.items()}, truth)
    neighbor_choice = choose_by_validation(
        {count: top_two(scores) for count, scores in neighbor_candidates.items()}, truth
    )
    lr_valid, xgb_valid = lr_candidates[lr_choice], xgb_candidates[xgb_choice]
    vote_choice = choose_by_validation(
        {w: top_two((1-w)*lr_valid + w*xgb_valid) for w in vote_weights}, truth
    )

    pairs, linear, boost, nearest = cv_fit_options(
        outer_fit, outer_test, [lr_choice], [xgb_choice], [neighbor_choice],
    )
    lr_test, xgb_test = linear[lr_choice], boost[xgb_choice]
    fit_y = labels[outer_fit]
    prior, _ = prior_scores(categories[outer_fit], fit_y, categories[outer_test])
    predictions = {
        "Global frequency": top_two(np.broadcast_to(fit_y.mean(axis=0), prior.shape)),
        "A Category frequency": top_two(prior),
        "kNN": top_two(nearest[neighbor_choice]),
        "Gini decision tree": top_two(learner("Decision tree", pairs["PCA product name + appearance"], fit_y, 5)),
        "TF-IDF logistic regression": top_two(lr_test),
        "XGBoost": top_two(xgb_test),
        "Soft voting": top_two((1-vote_choice)*lr_test + vote_choice*xgb_test),
    }
    fold_settings.append({"Fold": fold, "Test notices": len(outer_test),
                          "kNN neighbors": neighbor_choice, "Gini depth": 5,
                          "Logistic regression C": lr_choice, "XGBoost depth": xgb_choice[0],
                          "XGBoost voting weight": vote_choice})
    seen[outer_test] += 1
    for name, predicted in predictions.items():
        assert (predicted.sum(axis=1) == 2).all()
        oof.setdefault(name, np.zeros_like(labels))[outer_test] = predicted
        fold_metrics.append({"Fold": fold, "Model": name, **score_metrics(labels[outer_test], predicted)})

assert (seen == 1).all()
fold_table = pd.DataFrame(fold_metrics)
summary_cv = pd.DataFrame([
    {"Model": name, **score_metrics(labels, predicted)} for name, predicted in oof.items()
]).set_index("Model")
summary_cv["Mean fold micro-F1"] = fold_table.groupby("Model")["micro-F1"].mean()
summary_cv["Across-fold SD"] = fold_table.groupby("Model")["micro-F1"].std()
display(summary_cv.round(4))
display(pd.DataFrame(fold_settings))
display(fold_table.pivot(
    index="Model", columns="Fold", values="micro-F1"
).round(4))

# A reference label is recovered when it is among the two predicted labels.
by_hazard = pd.DataFrame([
    {"Model": model, "Hazard": hazard, "Reference notices": int(labels[:, column].sum()),
     "Recovered": int((predicted[:, column] & labels[:, column]).sum())}
    for model, predicted in oof.items()
    for column, hazard in enumerate(hazards)
])
by_hazard["Recovered share"] = by_hazard["Recovered"] / by_hazard["Reference notices"]
display(by_hazard.pivot(index="Model", columns="Hazard", values="Recovered share").round(4))

paired_changes = []
for first, second in (
    ("Gini decision tree", "XGBoost"),
    ("TF-IDF logistic regression", "Soft voting"),
    ("A Category frequency", "Soft voting"),
):
    left = (oof[first] & labels).any(axis=1)
    right = (oof[second] & labels).any(axis=1)
    paired_changes.append({"Baseline": first, "Compared model": second,
                           "Gains": int((right & ~left).sum()), "Losses": int((left & ~right).sum()),
                           "Net gain": int(right.sum() - left.sum())})
display(pd.DataFrame(paired_changes))

category_table = pd.DataFrame(categories, columns=category_names)
hazard_table = pd.DataFrame(labels, columns=hazards)
baseline_ranking = np.empty(labels.shape, dtype=int)
apriori_top1 = np.empty(len(labels), dtype=int)

for fitted, held in grouped_splits(all_rows, 5):
    scores, _ = prior_scores(categories[fitted], labels[fitted], categories[held])
    baseline_ranking[held] = np.argsort(-scores, axis=1, kind="stable")
    rules = highlight_rules(category_hazard_rules(category_table.iloc[fitted], hazard_table.iloc[fitted]))
    suggested = baseline_ranking[held, 0].copy()
    assigned = np.zeros(len(held), dtype=bool)
    for cat, hazard in rules[["Product category", "Hazard label"]].itertuples(index=False, name=None):
        applies = categories[held, category_names.index(cat)] & ~assigned
        suggested[applies] = hazards.index(hazard)
        assigned |= applies
    apriori_top1[held] = suggested

one_label = []
for method, predicted in (("Category frequency", baseline_ranking[:, 0]),
                          ("Apriori representative rule", apriori_top1)):
    correct = int(labels[all_rows, predicted].sum())
    one_label.append({"Method": method, "Hits": correct, "Hit@1": correct / len(labels),
                      "Micro precision": correct / len(predicted),
                      "Micro recall": correct / labels.sum()})
one_label = pd.DataFrame(one_label)
display(one_label.round(4))

budget_rows = []
for size in (1, 2, 3):
    matched = np.take_along_axis(labels, baseline_ranking[:, :size], axis=1).any(axis=1)
    budget_rows.append({"Suggestions": size, "Hits": int(matched.sum()), "Hit rate": matched.mean()})
budget = pd.DataFrame(budget_rows)
budget["Added hits"] = budget["Hits"].diff().astype("Int64")
display(budget.round({"Hit rate": 4}))

cumulative_inputs = [
    "Product category",
    "+ Product name",
    "+ Visual description",
]
visual_only_name = "Product category + visual description"
ablation_oof = {}
for fitted, held in grouped_splits(all_rows, 5):
    pairs = make_features(fitted, held, reduce_text=False)
    categories_pair = (categories[fitted], categories[held])
    name_pair = pairs["TF-IDF product name"]
    text_pair = pairs["TF-IDF product name + appearance"]
    visual_only = tuple(
        sparse.hstack((category, both[:, name.shape[1]:]), format="csr")
        for category, both, name in zip(categories_pair, text_pair, name_pair, strict=True)
    )
    inputs = dict(zip(cumulative_inputs, (categories_pair, name_pair, text_pair), strict=True))
    inputs[visual_only_name] = visual_only
    for name, pair in inputs.items():
        scores = learner("Logistic regression", pair, labels[fitted], 2.0)
        ablation_oof.setdefault(name, np.zeros_like(labels))[held] = top_two(scores)

input_effect = pd.DataFrame([
    {"Inputs": name, **score_metrics(labels, ablation_oof[name])}
    for name in cumulative_inputs
])
input_effect["Hit@2 change (pts)"] = 100 * input_effect["Hit@2"].diff()
display(input_effect.round({"Hit@2": 4, "micro-F1": 4, "macro-F1": 4, "Hit@2 change (pts)": 2}))

# Compare each text field on top of the same product-category input.
text_fields_compared = pd.DataFrame([
    {"Inputs": label, **score_metrics(labels, ablation_oof[name])}
    for label, name in [
        ("Product category + product name", "+ Product name"),
        (visual_only_name, visual_only_name),
    ]
])
display(text_fields_compared.round(4))

category_table = pd.DataFrame(categories, columns=category_names)
hazard_table = pd.DataFrame(labels, columns=hazards)
rule_checks = []
for fitted, held in grouped_splits(all_rows, 5):
    fitted_rules = highlight_rules(category_hazard_rules(
        category_table.iloc[fitted], hazard_table.iloc[fitted],
    ))
    for category, hazard in fitted_rules[["Product category", "Hazard label"]].itertuples(index=False, name=None):
        group = categories[held, category_names.index(category)]
        if not group.any():
            continue
        column = hazards.index(hazard)
        observed = labels[held, column]
        suggested = oof["Soft voting"][held, column]
        rule_checks.append({
            "Product category": category, "Hazard label": hazard, "Category notices": int(group.sum()),
            "Holdout notices": len(held), "Category label count": int(observed[group].sum()),
            "Holdout label count": int(observed.sum()), "Category prediction count": int(suggested[group].sum()),
            "Holdout prediction count": int(suggested.sum()),
            "Label share higher in category": observed[group].mean() > observed.mean(),
            "Prediction share higher in category": suggested[group].mean() > suggested.mean(),
        })

checks = pd.DataFrame(rule_checks)
rule_totals = []
for (category, hazard), records_for_rule in checks.groupby(["Product category", "Hazard label"]):
    if len(records_for_rule) < 3:
        continue
    totals = records_for_rule.sum(numeric_only=True)
    rule_totals.append({
        "Product category": category, "Hazard label": hazard, "Folds selecting rule": len(records_for_rule),
        "Folds with higher label share": int(totals["Label share higher in category"]),
        "Category holdout labels": f'{totals["Category label count"]}/{totals["Category notices"]}',
        "Label share: category / overall": f'{totals["Category label count"]/totals["Category notices"]:.1%} / {totals["Holdout label count"]/totals["Holdout notices"]:.1%}',
        "Folds with higher prediction share": int(totals["Prediction share higher in category"]),
        "Prediction share: category / overall": f'{totals["Category prediction count"]/totals["Category notices"]:.1%} / {totals["Holdout prediction count"]/totals["Holdout notices"]:.1%}',
    })
rule_confirmation = pd.DataFrame(rule_totals)
display(rule_confirmation)

case = records.loc[records["recall_number"].eq("13-231")].iloc[0]
case_index = case.name
display(pd.DataFrame([{
    "Notice": case.recall_number,
    "Soft voting shortlist": ", ".join(np.array(hazards)[oof["Soft voting"][case_index]]),
    "Reference label": ", ".join(case.hazard_classification),
    "Official failure wording": case.official["hazard_description"],
    "CPSC source": case.official["url"],
}]))

def config(kind, feature, option):
    return (kind, feature, option)


CONFIGS = (
    [config("Bernoulli naive Bayes", "TF-IDF product name + appearance", alpha) for alpha in (0.5, 1.0)]
    + [config(kind, feat, c) for kind in ("Logistic regression", "Linear SVM")
       for feat in ("TF-IDF product name", "TF-IDF product name + appearance")
       for c in (0.5, 2.0)]
    + [config("Decision tree", "PCA product name + appearance", depth) for depth in (5, 9)]
    + [config("kNN", feat, k) for feat in ("TF-IDF product name + appearance",) for k in (7, 21, 51)]
    + [config("XGBoost", feat, setting) for feat in ("PCA product name", "PCA product name + appearance")
       for setting in ((3, 100), (5, 100))]
)


def evaluation_row(name, feature, parameter, scores, truth):
    return {"Model": name, "Features": feature, "Parameters": str(parameter), **score_metrics(truth, top_two(scores))}


def select_one(rows):
    table = pd.DataFrame(rows)
    return int(table.sort_values(["micro-F1", "macro-F1"], ascending=False, kind="stable").index[0])


def fit_and_score(fit_rows, query_rows, model_config):
    pairs = make_features(fit_rows, query_rows)
    outputs = {}
    y_fit = labels[fit_rows]
    outputs["Global frequency"] = np.broadcast_to(y_fit.mean(axis=0), labels[query_rows].shape)
    outputs["A Category prior"], _ = prior_scores(categories[fit_rows], y_fit, categories[query_rows])
    for run in model_config:
        kind, feat, option = run
        outputs[run] = learner(kind, pairs[feat], y_fit, option)
    shared, known, routed, routing_hit = category_experts(pairs, fit_rows, query_rows)
    for weight in (0.5, 0.85):
        outputs[("Known-category experts", weight)] = shared * (1 - weight) + known * weight
        outputs[("Gini category routing", weight)] = shared * (1 - weight) + routed * weight
    outputs["Global model without category"] = shared
    return outputs, routing_hit


VALID = {part: labels[ids] for part, ids in [("val", validate), ("test", test)]}
val_outputs, validation_routing = fit_and_score(train, validate, CONFIGS)
val_rows = []
val_key = []
for key, scores in val_outputs.items():
    if isinstance(key, str):
        row = evaluation_row(key, "", "", scores, VALID["val"])
    elif len(key) == 2:
        row = evaluation_row(key[0], "Product name + appearance with category routing",
                             key[1], scores, VALID["val"])
    else:
        row = evaluation_row(*key, scores, VALID["val"])
    val_rows.append(row)
    val_key.append(key)

# Compare soft-voting options on validation only, using each family's chosen configuration.
by_family = {}
for family in sorted(set(row["Model"] for row in val_rows)):
    family_positions = [i for i, row in enumerate(val_rows) if row["Model"] == family]
    by_family[family] = val_key[family_positions[select_one([val_rows[i] for i in family_positions])]]

linear_key, boost_key = by_family["Logistic regression"], by_family["XGBoost"]
for weight in (0.25, 0.5, 0.75):
    key = ("Soft voting", weight)
    scores = (1 - weight) * val_outputs[linear_key] + weight * val_outputs[boost_key]
    val_outputs[key] = scores
    val_rows.append(evaluation_row(key[0], "Best validation logistic regression + XGBoost", weight, scores, VALID["val"]))
    val_key.append(key)
vote_positions = [i for i, key in enumerate(val_key) if isinstance(key, tuple) and key[0] == "Soft voting"]
by_family["Soft voting"] = val_key[vote_positions[select_one([val_rows[i] for i in vote_positions])]]
validation = pd.DataFrame(val_rows)
display(validation.sort_values(["micro-F1", "macro-F1"], ascending=False, kind="stable").round(4))

# The design task assumes category membership is available. Keep the inferred route as a separate scenario.
primary = [name for name in by_family if name not in ("Gini category routing", "Global model without category")]
selected = [by_family[name] for name in primary]
where_selected = [val_key.index(key) for key in selected]
winner = selected[select_one([val_rows[i] for i in where_selected])]
display(pd.DataFrame([val_rows[val_key.index(winner)]]).round(4).rename(index={0: "Selected on validation"}))

# Retrain the already-chosen configurations on all pre-2019 history.
refit_configs = [key for key in selected if isinstance(key, tuple) and len(key) == 3]
test_outputs, test_routing = fit_and_score(history, test, refit_configs)
vote_group, weight = by_family["Soft voting"]
test_outputs[by_family["Soft voting"]] = (1 - weight) * test_outputs[linear_key] + weight * test_outputs[boost_key]

chosen = [*selected, by_family["Gini category routing"], "Global model without category"]
test_rows = []
for key in chosen:
    row = val_rows[val_key.index(key)].copy()
    for metric in ["Hits", "Hit@2", "micro-F1", "macro-F1"]:
        row.pop(metric)
    row["Selected on validation"] = "Yes" if key == winner else ""
    test_rows.append({**row, **score_metrics(VALID["test"], top_two(test_outputs[key]))})
test_table = pd.DataFrame(test_rows).sort_values("micro-F1", ascending=False, kind="stable")
display(test_table[["Model", "Features", "Parameters", "Selected on validation", "Hits", "Hit@2", "micro-F1", "macro-F1"]].round(4))
display(pd.Series({"Validation category routing hit rate": validation_routing,
                   "Test category routing hit rate": test_routing}, name="Text-only Gini category prediction").to_frame())

predicted = top_two(test_outputs[winner])
baseline = top_two(test_outputs["A Category prior"])
actual = VALID["test"]
results = pd.DataFrame({
    "Hazard label": hazards,
    "Reference count": actual.sum(axis=0),
    "A hits": (baseline & actual).sum(axis=0),
    "Selected model hits": (predicted & actual).sum(axis=0),
})
results["Change in hits"] = results["Selected model hits"] - results["A hits"]
display(results.sort_values("Reference count", ascending=False).reset_index(drop=True))

rng = np.random.default_rng(SEED)
draws = rng.integers(len(test), size=(2000, len(test)))
denominator = actual.sum(axis=1) + 2
actual_tp = (predicted & actual).sum(axis=1)
bootstrap_results = []
for reference, predictions in [
    ("A Category prior", baseline), ("Validation-selected logistic regression", top_two(test_outputs[linear_key]))
]:
    match_difference = actual_tp - (predictions & actual).sum(axis=1)
    delta = 2 * match_difference[draws].sum(axis=1) / denominator[draws].sum(axis=1)
    observed_delta = 2 * match_difference.sum() / denominator.sum()
    interval = np.quantile(delta, [0.025, 0.975])
    bootstrap_results.append({"Reference": reference, "micro-F1 difference": observed_delta,
                              "Paired bootstrap lower bound": interval[0], "Paired bootstrap upper bound": interval[1]})
interval_table = pd.DataFrame(bootstrap_results).set_index("Reference")
display(interval_table.round(4))

followup = records["official"].map(lambda item: item["title"]).iloc[test].str.contains(
    r"\b(?:expand\w*|re[- ]?announc\w*)\b", regex=True, case=False
).to_numpy()
without = ~followup
if (~without).any():
    display(pd.DataFrame([
        {"Subset": "Titles without expansion or reannouncement", "Notice count": int(without.sum()),
         "Model": name, **score_metrics(actual[without], matrix[without])}
        for name, matrix in [("A Category prior", baseline), ("Selected on validation", predicted)]
    ]).round(4))

def decode(matrix):
    return [", ".join(h for h, found in zip(hazards, row) if found) for row in matrix]
qualitative = records.iloc[test][["recall_number", "recall_date", "product_name"]].reset_index(drop=True)
qualitative["Reference hazard labels"] = decode(actual)
qualitative["A predictions"] = decode(baseline)
qualitative["Selected model predictions"] = decode(predicted)
winner_hit, a_hit = (predicted & actual).any(axis=1), (baseline & actual).any(axis=1)
display(qualitative.loc[winner_hit & ~a_hit].head(6))
display(qualitative.loc[a_hit & ~winner_hit].head(6))

from further_analysis import compare_case_rules, discover_rules

coverage, appearance_rules, failure_rules = discover_rules(records)
display(pd.DataFrame([coverage | {
    "Filtered appearance available": int(fields["visual_product_description"].map(bool).sum()),
    "Appearance-to-label candidate rules": len(appearance_rules),
    "Appearance-to-recall candidate rules": len(failure_rules),
}]))

case_terms = (
    (appearance_rules["Product category"].eq("CLOTHING_ACCESSORIES")
     & appearance_rules["Hazard label"].eq("CHOKING")
     & appearance_rules["Appearance term"].isin(["drawstring", "drawstrings"]))
    | (appearance_rules["Product category"].eq("FURNITURE")
       & appearance_rules["Hazard label"].eq("FALLING")
       & appearance_rules["Appearance term"].eq("seat"))
)
display(appearance_rules.loc[case_terms].round(3))

clothing_terms = (
    failure_rules["Product category"].eq("CLOTHING_ACCESSORIES")
    & failure_rules["Hazard label"].eq("CHOKING")
    & failure_rules["Appearance term"].isin(["drawstring", "drawstrings"])
    & failure_rules["Recall term"].isin(["hood", "drawstring", "drawstrings"])
)
furniture_terms = (
    failure_rules["Product category"].eq("FURNITURE")
    & failure_rules["Hazard label"].eq("FALLING")
    & failure_rules["Appearance term"].eq("seat")
    & failure_rules["Recall term"].eq("break")
)
selected_failure_terms = failure_rules.loc[clothing_terms | furniture_terms]
display(selected_failure_terms.round(3))

case_checks = compare_case_rules(records)
display(case_checks.round(3))

examples = records.loc[records.recall_number.isin(["20-018", "05-561"]), [
    "recall_number", "product_name", "recall_description", "official",
]].copy()
examples["CPSC source"] = examples.pop("official").map(lambda notice: notice["url"])
display(examples)
