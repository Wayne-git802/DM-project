"""Independent checks for the tree path, appearance-only LR and grouped predictions."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier

from shared import OUT, SEED, H, X, Y, d, groups, measure, rank, save, split, text


def verify():
    # Appearance-only TF-IDF, no category columns.
    scores = np.zeros_like(Y, dtype=float)
    for f, (fit, held) in enumerate(split(np.arange(len(d)), 5), 1):

        def pair(field, analyzer="word", ng=(1, 2)):
            tf = TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ng,
                min_df=2,
                sublinear_tf=True,
                dtype=np.float32,
            )
            s = text[field]
            return tf.fit_transform(s.iloc[fit]), tf.transform(s.iloc[held])

        a, b = pair("visual_product_description")
        scores[held] = (
            OneVsRestClassifier(
                LogisticRegression(
                    C=2, max_iter=500, solver="liblinear", random_state=SEED
                )
            )
            .fit(a, Y[fit])
            .predict_proba(b)
        )
        if "13-231" not in set(d.recall_number.iloc[held]):
            continue
        i = np.flatnonzero(d.recall_number.iloc[held] == "13-231")[0]
        name = [
            sparse.hstack(blocks, format="csr")
            for blocks in zip(
                pair("product_name"), pair("product_name", "char_wb", (3, 4))
            )
        ]

        def project(m, n):
            p = PCA(n_components=32, svd_solver="arpack", random_state=SEED)
            return p.fit_transform(m), p.transform(n)

        tr, te = [
            np.column_stack(x)
            for x in zip((X[fit], X[held]), project(*name), project(a, b))
        ]

        def tree(h):
            return DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=20, random_state=SEED
            ).fit(tr, Y[fit, list(H).index(h)])

        model = tree("FALLING")
        t = model.tree_
        path = model.decision_path(te[[i]]).indices
        print(
            "fold",
            f,
            [
                (h, tree(h).predict_proba(te[[i]])[0, 1])
                for h in ["FALLING", "CRASH", "FIRE"]
            ],
        )
        records = []
        for node in path:
            c = t.feature[node]
            records.append(
                dict(
                    fold=f,
                    node=node,
                    feature_index=c,
                    value=te[i, c] if c >= 0 else None,
                    cutoff=t.threshold[node] if c >= 0 else None,
                    n=t.n_node_samples[node],
                    falls=round(t.n_node_samples[node] * t.value[node, 0, 1]),
                )
            )
        print(records)
        save(records, "tree_check")
    m = measure(Y, rank(scores)[0], 2)
    print("appearance", m)
    save([m], "appearance_check")
    a = pd.read_csv(OUT / "adaptive_predictions.csv", dtype={"id": str})
    assert a.id.is_unique and a.fixed_hit.sum() == 5415 and len(a) == len(d)
    assert np.array_equal(a.id, d.recall_number)
    assert pd.Series(a.fold).groupby(groups).nunique().max() == 1
    r = pd.read_csv(OUT / "retrieval_audit.csv")
    both = r.basic | r.cluster
    save(
        [
            dict(
                method=h,
                unique_to_union=sum(both & ~r[h] & r.fall),
                unique_to_other=sum(~both & r[h] & r.fall),
            )
            for h in [
                "budget248_TF-IDF",
                "budget248_SBERT",
                "budget248_Expanded + TF-IDF",
                "expanded",
            ]
        ],
        "retrieval_pairs",
    )
    assert sum(both & r.fall) == 139
    print("Verified tree path, folds, Top-2 and cluster counts.")
