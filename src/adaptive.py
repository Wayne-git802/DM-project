"""Fit fixed-C logistic scores and select the list policy inside outer training folds."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from shared import OUT, SEED, H, X, Y, d, groups, measure, rank, save, split, text


def lr(fit, test):
    parts = [(X[fit], X[test])]
    for col, an, ng in [
        ("product_name", "word", (1, 2)),
        ("product_name", "char_wb", (3, 4)),
        ("visual_product_description", "word", (1, 2)),
    ]:
        tf = TfidfVectorizer(
            analyzer=an, ngram_range=ng, min_df=2, sublinear_tf=True, dtype=np.float32
        )
        parts.append(
            (tf.fit_transform(text[col].iloc[fit]), tf.transform(text[col].iloc[test]))
        )
    a, b = [sparse.hstack(z, format="csr") for z in zip(*parts)]
    return (
        OneVsRestClassifier(
            LogisticRegression(C=2, max_iter=500, solver="liblinear", random_state=SEED)
        )
        .fit(a, Y[fit])
        .predict_proba(b)
    )


def policy(g1, g2, a, b):
    return np.where(g1 >= a, 1, np.where(g2 < b, 3, 2))


def adaptive():
    # Fixed C=2 follows the feature ablation. No outer labels enter policy fitting.
    budgets = [0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.10]
    n = len(d)
    pred = np.zeros(Y.shape, float)
    size = np.zeros((len(budgets), n), int)
    folds = np.zeros(n, int)
    tuning = []
    fold_table = []
    for f, (train, test) in enumerate(split(np.arange(n), 5), 1):
        print("Outer fold", f, flush=True)
        valid = np.full_like(pred, np.nan)
        for a, b in split(train, 4):
            valid[b] = lr(a, b)
        assert np.isfinite(valid[train]).all() and np.isnan(valid[test]).all()
        order, g1, g2 = rank(valid[train])
        truth = Y[train]
        target = measure(truth, order, 2)["hit_rate"]
        grid = []
        for a in [i / 40 for i in range(1, 42)]:
            for b in [i / 100 for i in range(0, 31, 2)]:
                k = policy(g1, g2, a, b)
                m = measure(truth, order, k)
                grid.append((m["total"], -m["hits"], a, b, m["hit_rate"], m["mean_k"]))
        selected = [
            min(t for t in grid if t[4] >= target - tol - 1e-12) for tol in budgets
        ]
        pred[test] = lr(train, test)
        folds[test] = f
        order, u, v = rank(pred[test])
        base = measure(Y[test], order, 2)
        for j, (_, __, a, b, val, avg) in enumerate(selected):
            k = policy(u, v, a, b)
            size[j, test] = k
            m = measure(Y[test], order, k)
            tuning.append(
                dict(
                    fold=f,
                    tolerance=budgets[j],
                    threshold_1=a,
                    threshold_3=b,
                    inner_top2=target,
                    inner_hit=val,
                    inner_k=avg,
                    outer_top2=base["hit_rate"],
                    **m,
                )
            )
            if budgets[j] == 0.01:
                fold_table.append(
                    dict(
                        fold=f,
                        n=len(test),
                        top2=base["hits"],
                        change=m["hits"] - base["hits"],
                        **m,
                    )
                )
        print(f, base["hits"], fold_table[-1], flush=True)
    assert (folds > 0).all() and (size > 0).all()
    order, g1, g2 = rank(pred)
    results = [dict(method=f"Top-{k}", **measure(Y, order, k)) for k in (1, 2, 3)]
    ks = size[budgets.index(0.01)]
    results.append(dict(method="Adaptive", **measure(Y, order, ks)))
    save(results, "adaptive")
    save(fold_table, "adaptive_folds")
    save(tuning, "adaptive_selection")
    save(
        [dict(tolerance=t, **measure(Y, order, k)) for t, k in zip(budgets, size)],
        "adaptive_curve",
    )
    gold = np.take_along_axis(Y, order, 1)
    fixed = gold[:, :2].any(1)
    hit = (gold & (np.arange(3) < ks[:, None])).any(1)
    save(
        dict(
            id=d.recall_number,
            fold=folds,
            k=ks,
            gap12=g1,
            gap23=g2,
            top1=H[order[:, 0]],
            top2=H[order[:, 1]],
            top3=H[order[:, 2]],
            fixed_hit=fixed,
            adaptive_hit=hit,
            **dict(zip(H, pred.T)),
        ),
        "adaptive_predictions",
    )
    ids, inv = np.unique(groups, return_inverse=True)
    change = np.bincount(inv, weights=hit.astype(int) - fixed)
    ct = np.bincount(inv)
    rng = np.random.default_rng(SEED)
    dif = []
    for _ in range(100):
        idx = rng.integers(0, len(ids), (100, len(ids)))
        dif.extend(change[idx].sum(1) / ct[idx].sum(1))
    save(
        [
            dict(
                gains=sum(hit & ~fixed),
                losses=sum(~hit & fixed),
                delta=hit.mean() - fixed.mean(),
                low=np.quantile(dif, 0.025),
                high=np.quantile(dif, 0.975),
                groups=len(ids),
            )
        ],
        "adaptive_paired",
    )
    print(results, flush=True)


def allocation():
    # Same number of short/medium/long lists in each fold, permuted independently of scores.
    a = pd.read_csv(OUT / "adaptive_predictions.csv", dtype={"id": str})
    assert np.array_equal(a.id, d.recall_number)
    ords = rank(a[H].to_numpy())[0]
    good = np.maximum.accumulate(np.take_along_axis(Y, ords, 1), axis=1)
    rng = np.random.default_rng(SEED)
    totals = np.zeros(10000, int)
    expected = 0
    for f in range(1, 6):
        mask = a.fold == f
        success = good[mask]
        k = a.k[mask].to_numpy() - 1
        expected += success.sum(0) @ np.bincount(k, minlength=3) / len(k)
        for j in range(len(totals)):
            totals[j] += success[np.arange(len(k)), rng.permutation(k)].sum()
    save(
        [
            dict(
                expected=expected,
                rate=expected / len(a),
                q025=np.quantile(totals, 0.025),
                q975=np.quantile(totals, 0.975),
                observed=a.adaptive_hit.sum(),
                tail=(1 + sum(totals >= a.adaptive_hit.sum())) / 10001,
            )
        ],
        "allocation_control",
    )
    by = []
    for j, h in enumerate(H):
        ref = Y[:, j]
        rank_h = np.where(ords == j, np.arange(1, 4), 4).min(1)
        by.append(
            dict(
                hazard=h,
                n=sum(ref),
                top2=sum(ref & (rank_h <= 2)),
                adaptive=sum(ref & (rank_h <= a.k)),
            )
        )
    save(by, "label_coverage")
