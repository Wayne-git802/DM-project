"""Explore hazard patterns across all notices with usable product text."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from threadpoolctl import threadpool_limits

from .data import DATA_DIR, product_text_variants

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
SEED = 2026


def embed_variants(fields, model_source):
    """Encode each nonempty variant and average its unit vectors per announcement."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(min(6, torch.get_num_threads()))
    options = {} if Path(model_source).is_dir() else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_source, **options)
    model = AutoModel.from_pretrained(
        model_source, use_safetensors=True, **options
    ).eval()
    features = {}
    with torch.inference_mode():
        for field, rows in fields.items():
            unique = sorted(set().union(*rows), key=lambda value: (len(value), value))
            if not unique:
                features[field] = np.zeros(
                    (len(rows), model.config.hidden_size), dtype=np.float32
                )
                continue

            batches = []
            for start in range(0, len(unique), 64):
                tokens = tokenizer(
                    unique[start : start + 64],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                batches.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
            lookup = dict(zip(unique, np.vstack(batches), strict=True))
            vectors = np.stack(
                [
                    np.mean([lookup[variant] for variant in row], axis=0)
                    if row
                    else np.zeros(model.config.hidden_size, dtype=np.float32)
                    for row in rows
                ]
            )
            features[field] = normalize(vectors)
    return features


def _project_text(fields):
    model = os.environ.get("RECALL_MINILM_PATH", MODEL_ID)
    matrix = np.column_stack(list(embed_variants(fields, model).values()))
    with threadpool_limits(limits=1, user_api="blas"):
        return PCA(
            n_components=48, svd_solver="randomized", random_state=SEED
        ).fit_transform(matrix)


def _bike_cluster(names, groups):
    bike = names.str.contains(r"\b(?:bicycles?|e[ -]?bikes?)\b", case=False, regex=True)
    return int(bike.groupby(groups).mean().idxmax())


def _fall_rates(actual, groups, bicycle_group):
    in_group = groups == bicycle_group
    table = pd.DataFrame(
        {
            "FALLING notices": [int(actual[in_group].sum()), int(actual.sum())],
            "Notices": [int(in_group.sum()), len(actual)],
        },
        index=["Bicycle-related cluster", "All eligible notices"],
    )
    table["Share"] = table["FALLING notices"] / table["Notices"]
    return table


def _examples(records, text, model, vectors):
    encoder = MultiLabelBinarizer()
    hazards = encoder.fit_transform(records["hazard_classification"])
    overall = hazards.mean(axis=0)
    distances = model.transform(vectors)
    examples = []
    for k in range(model.n_clusters):
        rows = np.flatnonzero(model.labels_ == k)
        share = hazards[rows].mean(axis=0)
        main_hazard = (share - overall).argmax()
        representative = rows[distances[rows, k].argmin()]
        examples.append(
            {
                "Cluster": k + 1,
                "Representative product": text.iloc[representative],
                "Hazard": encoder.classes_[main_hazard],
                "Notices": len(rows),
                "Cluster label share": share[main_hazard],
                "Overall label share": overall[main_hazard],
            }
        )
    return pd.DataFrame(examples)


def analyze_clusters(records, *, refit=False, return_assignments=False):
    """Fit and describe K-means on every notice with a usable name and appearance."""
    fields = product_text_variants(records)
    usable = fields["product_name"].map(bool) & fields[
        "visual_product_description"
    ].map(bool)
    rows = records.loc[usable]
    fields = {name: values.loc[usable] for name, values in fields.items()}
    if refit:
        vectors = _project_text(fields)
        source = "MiniLM and PCA fitted on the full eligible collection"
    else:
        with np.load(DATA_DIR / "cluster_pca48.npz", allow_pickle=False) as saved:
            numbers = rows["recall_number"].to_numpy(dtype=str)
            if not np.array_equal(numbers, saved["all_numbers"]):
                raise ValueError(
                    "Use the packaged notices or call analyze_clusters with refit=True for new data."
                )
            vectors = saved["full_vectors"]
        source = "Prepared MiniLM and PCA coordinates for the full eligible collection"

    with (
        threadpool_limits(limits=1, user_api="blas"),
        threadpool_limits(limits=6, user_api="openmp"),
    ):
        candidates = []
        for k in (6, 9, 12, 15):
            model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(vectors)
            quality = silhouette_score(
                vectors, model.labels_, sample_size=1500, random_state=SEED
            )
            candidates.append((quality, model))
        _, fitted = max(candidates, key=lambda candidate: candidate[0])
        memberships = fitted.labels_ + 1

    names = fields["product_name"].map(" ".join)
    fall = rows["hazard_classification"].map(lambda tags: "FALLING" in tags).to_numpy()
    bicycle_group = _bike_cluster(names, memberships)
    tables = {
        "coverage": pd.DataFrame(
            [
                {
                    "Coordinate source": source,
                    "Eligible notices": len(rows),
                    "Selected k": fitted.n_clusters,
                    "Bicycle group": bicycle_group,
                }
            ]
        ),
        "search": pd.DataFrame(
            [
                {"Clusters": model.n_clusters, "Silhouette score": value}
                for value, model in candidates
            ]
        ),
        "fall_shares": _fall_rates(fall, memberships, bicycle_group),
        "examples": _examples(rows, names, fitted, vectors),
    }

    if return_assignments:
        assignments = pd.Series(memberships, index=rows.index, name="cluster")
        return tables, assignments, vectors
    return tables
