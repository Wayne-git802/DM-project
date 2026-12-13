"""Fixed-k control for Sections 5.5 and 6.9. Select cases before inspecting labels."""

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from recall_project.clustering import DATA_DIR, _bike_cluster
from shared import SEED, C, H, X, Y, d, fields, names, save, text


def compare(method):
    use = fields["product_name"].map(bool) & fields["visual_product_description"].map(
        bool
    )
    ii = np.flatnonzero(use)
    ids = d.recall_number.iloc[ii].to_numpy(str)
    if method == "binary":
        data = hstack(
            [
                normalize(
                    CountVectorizer(binary=True, min_df=2).fit_transform(
                        text[k].iloc[ii]
                    )
                )
                for k in ("product_name", "visual_product_description")
            ],
            format="csr",
        )
    elif method == "semantic":
        with np.load(DATA_DIR / "cluster_pca48.npz") as cache:
            assert np.array_equal(cache["all_numbers"], ids)
            data = cache["full_vectors"]
    else:
        raise ValueError(method)
    eligible = X[ii, list(C.classes_).index("TRANSPORTATION")].astype(bool)
    basic = names.iloc[ii].str.contains(r"\bbicycles?\b").to_numpy() & eligible
    results = []
    assign = pd.DataFrame(dict(id=ids, basic=basic, transport=eligible))
    model = KMeans(n_clusters=15, n_init=20, random_state=SEED).fit(data)
    labels = model.labels_ + 1
    g = _bike_cluster(text["product_name"].iloc[ii], labels)
    sil = silhouette_score(data, labels, sample_size=1500, random_state=SEED)
    distance = model.transform(data)[:, g - 1]
    inside = labels == g
    others = np.flatnonzero(eligible & ~basic)
    ranked = others[np.lexsort((ids[others], distance[others]))]
    fixed = basic.copy()
    fixed[ranked[: 248 - basic.sum()]] = True
    assign[method] = labels
    assign[method + "_fixed"] = fixed
    # Use hazard labels only after all retrieval masks are constructed.
    y = Y[ii, list(H).index("FALLING")]
    for label, mask in [
        ("whole cluster", inside),
        ("transport cluster", inside & eligible),
        ("keyword union", (inside | basic) & eligible),
        ("keyword then centroid", fixed),
    ]:
        results.append(
            [
                method,
                g,
                sil,
                label,
                mask.sum(),
                sum(mask & y),
                y[mask].mean(),
                sum(mask & ~basic & y),
            ]
        )
    df = pd.DataFrame(
        results,
        columns="method cluster silhouette sample n falls precision outside_keyword".split(),
    )
    print(df.to_string(index=False))
    save(df, method + "_control")
    save(assign, method + "_memberships")
