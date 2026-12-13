"""Grouped hazard prediction, with a shared base-model pipeline for both ensemble levels."""

from dataclasses import dataclass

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
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRanker

from .association import category_hazard_rules, highlight_rules
from .data import announcement_groups, product_text_variants

SEED = 2026
BASE_SETTINGS = {
    "Logistic regression": (0.5, 2.0),
    "XGBoost": (3, 5),
    "kNN": (7, 21, 51),
}
BASE_MODELS = tuple(BASE_SETTINGS)
CATEGORY = "Category frequency"
GINI = "Gini decision tree"
FIXED_VOTE = "Soft vote 75/25"
TUNED_VOTE = "Tuned global vote"
STACK_TWO = "Hazard-wise stack (2)"
STACK_THREE = "Hazard-wise stack (3)"
RANK_STACK = "Ranking stack"
STACKS = (TUNED_VOTE, STACK_TWO, STACK_THREE, RANK_STACK)


def top_labels(scores, count=2):
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :count]
    chosen = np.zeros(scores.shape, dtype=bool)
    chosen[np.arange(len(scores))[:, None], indices] = True
    return chosen


def score(actual, chosen):
    matched = actual & chosen
    hits = int(matched.any(axis=1).sum())
    return {
        "Notices": len(actual),
        "Hits": hits,
        "Hit@2": hits / len(actual),
        "micro-F1": float(2 * matched.sum() / (actual.sum() + chosen.sum())),
        "macro-F1": float(f1_score(actual, chosen, average="macro", zero_division=0)),
    }


def _selection_key(actual, scores):
    result = score(actual, top_labels(scores))
    return result["micro-F1"], result["macro-F1"]


def _predict_binary(estimator, pair, actual):
    model = OneVsRestClassifier(estimator)
    return model.fit(pair[0], actual).predict_proba(pair[1])


def _logistic(pair, actual, c):
    return _predict_binary(
        LogisticRegression(C=c, max_iter=500, solver="liblinear"), pair, actual
    )


def _neighbor_scores(pair, actual, k):
    x_fit, x_query = pair
    model = NearestNeighbors(
        n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=4
    )
    distance, indices = model.fit(x_fit).kneighbors(x_query)
    weights = np.maximum(1 - distance, 0)
    votes = actual[indices]
    weighted = (votes * weights[:, :, None]).sum(axis=1)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weighted, total, out=votes.mean(axis=1), where=total > 0)


def _vote(scores, weight):
    return (1 - weight) * scores[:, :, 0] + weight * scores[:, :, 1]


def _logistic_stack(train_scores, target, query_scores):
    combined = np.empty(query_scores.shape[:2], dtype=float)
    coefficients = np.full((target.shape[1], train_scores.shape[2]), np.nan)
    for col, actual in enumerate(target.T):
        if actual.all() or not actual.any():
            combined[:, col] = actual.mean()
            continue
        learner = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.2, solver="lbfgs", max_iter=500),
        )
        learner.fit(train_scores[:, col, :], actual)
        combined[:, col] = learner.predict_proba(query_scores[:, col, :])[:, 1]
        coefficients[col] = learner[-1].coef_[0]
    return combined, coefficients


@dataclass
class FoldResult:
    predictions: dict
    settings: dict
    coefficients: np.ndarray
    input_predictions: dict
    category_ranking: np.ndarray | None
    apriori_top_one: np.ndarray | None
    rule_checks: list


class HazardStudy:
    """The common dataset, features, split policy, and prediction procedures."""

    def __init__(self, records):
        self.category_tags = self._indicator_table(records["product_classification"])
        self.hazard_tags = self._indicator_table(records["hazard_classification"])
        self.categories = self.category_tags.to_numpy()
        self.labels = self.hazard_tags.to_numpy()
        self.hazards = self.hazard_tags.columns.to_numpy()
        self.groups = announcement_groups(records).to_numpy()
        self.years = pd.to_datetime(records["recall_date"]).dt.year.to_numpy()
        self.text = {
            field: variants.map(" ".join)
            for field, variants in product_text_variants(records).items()
        }
        self.text_available = np.column_stack(
            [values.ne("").to_numpy() for values in self.text.values()]
        )
        self.rows = np.arange(len(records))
        if not self.labels.any(axis=1).all():
            raise ValueError("Each notice needs at least one reference hazard label.")

    @staticmethod
    def _indicator_table(tags):
        encoder = MultiLabelBinarizer()
        matrix = encoder.fit_transform(tags).astype(bool)
        return pd.DataFrame(matrix, index=tags.index, columns=encoder.classes_)

    def splits(self, rows, count):
        actual = self.labels[rows]
        # Stratify a multilabel notice by its rarest reference hazard in this partition.
        stratum = np.where(actual, actual.sum(axis=0), np.inf).argmin(axis=1)
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=SEED)
        for fit_indices, test_indices in splitter.split(
            rows, stratum, self.groups[rows]
        ):
            fit, test = rows[fit_indices], rows[test_indices]
            assert not np.intersect1d(self.groups[fit], self.groups[test]).size
            yield fit, test

    def _features(self, fit, query):
        def tfidf(field, analyzer, ngrams):
            encoder = TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngrams,
                min_df=2,
                sublinear_tf=True,
                dtype=np.float32,
            )
            return encoder.fit_transform(self.text[field].iloc[fit]), encoder.transform(
                self.text[field].iloc[query]
            )

        def concatenate(*pairs):
            return tuple(sparse.hstack(parts, format="csr") for parts in zip(*pairs))

        def reduce(pair):
            pca = PCA(n_components=32, svd_solver="arpack", random_state=SEED)
            return pca.fit_transform(pair[0]), pca.transform(pair[1])

        name_words = tfidf("product_name", "word", (1, 2))
        name_chars = tfidf("product_name", "char_wb", (3, 4))
        names = concatenate(name_words, name_chars)
        appearance = tfidf("visual_product_description", "word", (1, 2))
        category_flags = (self.categories[fit], self.categories[query])
        category = tuple(matrix.astype(np.float32) for matrix in category_flags)
        return {
            "Product category": category_flags,
            "+ Product name": concatenate(category, names),
            "+ Visual description": concatenate(category, names, appearance),
            "Tree features": tuple(
                np.column_stack(parts)
                for parts in zip(category, reduce(names), reduce(appearance))
            ),
        }

    def _base_candidates(self, fit, features, settings):
        text_pair = features["+ Visual description"]
        tree_pair = features["Tree features"]
        actual = self.labels[fit]
        result = {}
        for c in settings["Logistic regression"]:
            result["Logistic regression", c] = _logistic(text_pair, actual, c)
        for depth in settings["XGBoost"]:
            estimator = XGBClassifier(
                max_depth=depth,
                n_estimators=100,
                tree_method="hist",
                learning_rate=0.10,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=4,
                random_state=SEED,
                eval_metric="logloss",
            )
            result["XGBoost", depth] = _predict_binary(estimator, tree_pair, actual)
        for k in settings["kNN"]:
            result["kNN", k] = _neighbor_scores(text_pair, actual, k)
        return result

    def _choose_base(self, fit, validation):
        candidates = self._base_candidates(
            fit, self._features(fit, validation), BASE_SETTINGS
        )
        return {
            name: max(
                options,
                key=lambda option: _selection_key(
                    self.labels[validation], candidates[name, option]
                ),
            )
            for name, options in BASE_SETTINGS.items()
        }

    def _selected_base(self, fit, features, chosen):
        packed = self._base_candidates(
            fit, features, {name: (value,) for name, value in chosen.items()}
        )
        return np.stack([packed[name, chosen[name]] for name in BASE_MODELS], axis=2)

    def _stack_training_scores(self, outer_train, inner_splits):
        row_positions = pd.Series(np.arange(len(outer_train)), index=outer_train)
        shape = (len(outer_train), len(self.hazards), len(BASE_MODELS))
        held_scores = np.full(shape, np.nan)
        for fit, held in inner_splits:
            # Tune and refit using groups in fit before scoring groups in held.
            setting = self._choose_base(*next(self.splits(fit, 3)))
            held_scores[row_positions.loc[held].to_numpy()] = self._selected_base(
                fit,
                self._features(fit, held),
                setting,
            )
        assert np.isfinite(held_scores).all()
        return held_scores

    def _ranking_inputs(self, scores, rows):
        n_notices, n_hazards, n_models = scores.shape
        ranks = (rankdata(-scores, axis=1, method="average") - 1) / (n_hazards - 1)
        gaps = scores.max(axis=1, keepdims=True) - scores
        per_model = [matrix.reshape(-1, n_models) for matrix in (scores, ranks, gaps)]
        label_identity = np.tile(np.eye(n_hazards, dtype=np.float32), (n_notices, 1))
        per_notice = np.column_stack((self.categories[rows], self.text_available[rows]))
        context = np.repeat(per_notice, n_hazards, axis=0)
        return np.column_stack((*per_model, label_identity, context)).astype(np.float32)

    def _rank_stack(self, train_scores, train, query_scores, test):
        ranker = XGBRanker(
            objective="rank:ndcg",
            eval_metric="ndcg@2",
            lambdarank_pair_method="topk",
            lambdarank_num_pair_per_sample=2,
            n_estimators=140,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=10,
            reg_lambda=4,
            subsample=0.85,
            colsample_bytree=0.9,
            tree_method="hist",
            n_jobs=4,
            random_state=SEED,
        )
        group_sizes = np.full(len(train), len(self.hazards), dtype=np.uint32)
        ranker.fit(
            self._ranking_inputs(train_scores, train),
            self.labels[train].ravel(),
            group=group_sizes,
        )
        return ranker.predict(self._ranking_inputs(query_scores, test)).reshape(
            len(test), len(self.hazards)
        )

    def _category_scores(self, fit, query):
        fit_cat, query_cat = self.categories[fit], self.categories[query]
        fit_y = self.labels[fit]
        joint = fit_cat.astype(np.float64).T @ fit_y
        count = fit_cat.sum(axis=0)[:, None]
        rate = fit_y.mean(axis=0)
        category_rates = np.divide(
            joint, count, out=np.broadcast_to(rate, joint.shape).copy(), where=count > 0
        )
        memberships = query_cat.sum(axis=1, keepdims=True)
        return np.divide(
            query_cat @ category_rates,
            memberships,
            out=np.broadcast_to(rate, (len(query), len(rate))).copy(),
            where=memberships > 0,
        )

    def _apriori_check(self, fit, test, fallback):
        rules = highlight_rules(
            category_hazard_rules(
                self.category_tags.iloc[fit], self.hazard_tags.iloc[fit]
            )
        )
        suggested = fallback.copy()
        assigned = np.zeros(len(test), dtype=bool)
        checks = []
        for category, hazard in rules[["Product category", "Hazard label"]].itertuples(
            index=False, name=None
        ):
            group = self.category_tags[category].to_numpy()[test]
            col = self.hazard_tags.columns.get_loc(hazard)
            applies = group & ~assigned
            suggested[applies] = col
            assigned |= applies
            if group.any():
                observed = self.labels[test, col]
                checks.append(
                    {
                        "Product category": category,
                        "Hazard label": hazard,
                        "Higher share on held-out notices": observed[group].mean()
                        > observed.mean(),
                    }
                )
        return suggested, checks

    def evaluate(self, fit, test, *, tuning_split=None, classroom_checks=False):
        assert not np.intersect1d(self.groups[fit], self.groups[test]).size
        inner_splits = list(self.splits(fit, 4))
        training = self._stack_training_scores(fit, inner_splits)
        settings = self._choose_base(
            *(tuning_split if tuning_split is not None else inner_splits[0])
        )
        features = self._features(fit, test)
        query = self._selected_base(fit, features, settings)
        actual = self.labels[fit]
        vote_weight = max(
            np.linspace(0, 1, 21),
            key=lambda weight: (
                *_selection_key(actual, _vote(training, weight)),
                -abs(weight - 0.25),
            ),
        )

        results = {name: query[:, :, i] for i, name in enumerate(BASE_MODELS)}
        results[FIXED_VOTE] = _vote(query, 0.25)
        results[TUNED_VOTE] = _vote(query, vote_weight)
        results[STACK_TWO], _ = _logistic_stack(
            training[:, :, :2], actual, query[:, :, :2]
        )
        results[STACK_THREE], coefficients = _logistic_stack(training, actual, query)
        results[RANK_STACK] = self._rank_stack(training, fit, query, test)

        ablation, checks = {}, []
        category_ranking = apriori_top_one = None
        if classroom_checks:
            results[CATEGORY] = self._category_scores(fit, test)
            category_ranking = np.argsort(-results[CATEGORY], axis=1, kind="stable")
            apriori_top_one, checks = self._apriori_check(
                fit, test, category_ranking[:, 0]
            )
            results[GINI] = _predict_binary(
                DecisionTreeClassifier(
                    max_depth=5, min_samples_leaf=20, random_state=SEED
                ),
                features["Tree features"],
                actual,
            )
            for field, pair in features.items():
                if field == "Tree features":
                    continue
                fitted = (
                    results[BASE_MODELS[0]]
                    if field == "+ Visual description"
                    and settings[BASE_MODELS[0]] == 2.0
                    else _logistic(pair, actual, 2.0)
                )
                ablation[field] = top_labels(fitted)

        predictions = {name: top_labels(value) for name, value in results.items()}
        assert all((choice.sum(axis=1) == 2).all() for choice in predictions.values())
        return FoldResult(
            predictions,
            {"Tuned XGBoost share": float(vote_weight), **settings},
            coefficients,
            ablation,
            category_ranking,
            apriori_top_one,
            checks,
        )

    def grouped_evaluation(self):
        predictions, inputs = {}, {}
        fold_settings, fold_scores, coefficients, rule_checks = [], [], [], []
        category_ranking = np.empty_like(self.labels, dtype=int)
        apriori_top_one = np.empty(len(self.rows), dtype=int)
        seen = np.zeros(len(self.rows), dtype=int)
        with threadpool_limits(limits=1, user_api="blas"):
            for fold, (fit, test) in enumerate(self.splits(self.rows, 5), start=1):
                result = self.evaluate(fit, test, classroom_checks=True)
                seen[test] += 1
                category_ranking[test] = result.category_ranking
                apriori_top_one[test] = result.apriori_top_one
                rule_checks.extend(result.rule_checks)
                coefficients.append(result.coefficients)
                fold_settings.append(
                    {"Fold": fold, "Test notices": len(test), **result.settings}
                )
                for model, chosen in result.predictions.items():
                    predictions.setdefault(model, np.zeros_like(self.labels))[test] = (
                        chosen
                    )
                    fold_scores.append(
                        {
                            "Fold": fold,
                            "Model": model,
                            **score(self.labels[test], chosen),
                        }
                    )
                for name, chosen in result.input_predictions.items():
                    inputs.setdefault(name, np.zeros_like(self.labels))[test] = chosen
                print(
                    f"Finished grouped fold {fold}/5 ({len(test):,} notices).",
                    flush=True,
                )
        assert (seen == 1).all()
        return {
            "predictions": predictions,
            "inputs": inputs,
            "fold_settings": pd.DataFrame(fold_settings),
            "fold_scores": pd.DataFrame(fold_scores),
            "coefficients": np.nanmean(coefficients, axis=0),
            "category_ranking": category_ranking,
            "apriori_top_one": apriori_top_one,
            "rule_checks": pd.DataFrame(rule_checks),
        }

    def chronological_evaluation(self):
        test = self.rows[self.years >= 2019]
        earlier = self.rows[self.years < 2019]
        fit = earlier[~np.isin(self.groups[earlier], self.groups[test])]
        validation = fit[self.years[fit] >= 2014]
        tune_fit = fit[
            (self.years[fit] < 2014)
            & ~np.isin(self.groups[fit], self.groups[validation])
        ]
        print(
            f"Time check: {len(fit):,} earlier train, {len(test):,} later test, "
            f"{len(earlier) - len(fit):,} earlier notices purged by product group.",
            flush=True,
        )
        with threadpool_limits(limits=1, user_api="blas"):
            return test, self.evaluate(fit, test, tuning_split=(tune_fit, validation))


def model_table(actual, predictions):
    return pd.DataFrame(
        {name: score(actual, chosen) for name, chosen in predictions.items()}
    ).T.astype(
        {
            "Notices": "int64",
            "Hits": "int64",
        }
    )


def label_recovery(hazards, actual, predictions):
    return pd.DataFrame(
        {
            "Reference labels": actual.sum(axis=0),
            **{
                name: (actual & chosen).sum(axis=0)
                for name, chosen in predictions.items()
            },
        },
        index=hazards,
    ).rename_axis("Hazard label")


def paired_changes(study, rows, predictions, repetitions=2000):
    actual = study.labels[rows]
    hit = {name: (actual & chosen).any(axis=1) for name, chosen in predictions.items()}
    changes = np.column_stack(
        [hit[name].astype(int) - hit[FIXED_VOTE] for name in STACKS]
    )
    _, inverse = np.unique(study.groups[rows], return_inverse=True)
    sizes = np.bincount(inverse)
    by_group = np.column_stack(
        [np.bincount(inverse, weights=column) for column in changes.T]
    )
    rng = np.random.default_rng(SEED)
    replicates = []
    for first in range(0, repetitions, 100):
        groups = rng.integers(
            len(sizes), size=(min(100, repetitions - first), len(sizes))
        )
        replicates.append(
            by_group[groups].sum(axis=1) / sizes[groups].sum(axis=1)[:, None]
        )
    lower, upper = np.quantile(np.vstack(replicates), [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "New matches": (changes == 1).sum(axis=0),
            "Lost matches": (changes == -1).sum(axis=0),
            "Hit@2 change (pp)": 100 * changes.mean(axis=0),
            "95% low (pp)": 100 * lower,
            "95% high (pp)": 100 * upper,
        },
        index=STACKS,
    )
