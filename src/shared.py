"""Data views, group-preserving folds and prediction metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MultiLabelBinarizer

from recall_project.data import announcement_groups, load_notices, product_text_variants

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
OUT.mkdir(exist_ok=True)
SEED = 2026
d = load_notices()
assert len(d) == 6637
names = d.official.map(lambda v: v.get("product_name") or "").str.lower()
enc = MultiLabelBinarizer()
Y = enc.fit_transform(d.hazard_classification).astype(bool)
H = enc.classes_
C = MultiLabelBinarizer()
X = C.fit_transform(d.product_classification).astype(np.float32)
fields = product_text_variants(d)
text = {k: v.map(" ".join) for k, v in fields.items()}
groups = announcement_groups(d).to_numpy()


def save(data, name):
    pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def split(idx, n):
    # Recompute the rarest-label stratum using only the relevant partition.
    y = Y[idx]
    strata = np.where(y, y.sum(0), np.inf).argmin(1)
    for a, b in StratifiedGroupKFold(n, shuffle=True, random_state=SEED).split(
        idx, strata, groups[idx]
    ):
        fit, test = idx[a], idx[b]
        assert not set(groups[fit]) & set(groups[test])
        yield fit, test


def rank(s):
    order = np.argsort(-s, axis=1, kind="stable")[:, :3]
    v = np.take_along_axis(s, order, 1)
    return order, v[:, 0] - v[:, 1], v[:, 1] - v[:, 2]


def measure(y, order, k):
    k = np.broadcast_to(k, (len(y),))
    hits = (np.take_along_axis(y, order, 1) & (np.arange(3) < k[:, None])).sum(1)
    return dict(
        hits=int((hits > 0).sum()),
        hit_rate=(hits > 0).mean(),
        micro_f1=2 * hits.sum() / (k.sum() + y.sum()),
        mean_k=k.mean(),
        reduction=1 - k.mean() / 2,
        total=int(k.sum()),
        k1=sum(k == 1),
        k2=sum(k == 2),
        k3=sum(k == 3),
    )


def write_table(output, name, frame):
    frame.to_csv(output / f"{name}.csv", encoding="utf-8-sig")
