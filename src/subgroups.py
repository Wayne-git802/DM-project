"""Section 6.1. Term discovery, simulated removals and exact Holm tests."""

import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from shared import SEED, C, H, X, Y, d, names, save

# Exclusions are lexical. Remaining terms can describe a brand, part or style.
STOP = set(
    "and with the for from that into are other sold set sets kit kits model models series brand brands assorted various size sizes all type types products product accessory accessories pieces pack packs including replacement childrens children childs child kids boys girls infant infants baby toddler toddlers womens mens inch inches year years new".split()
)


def nameterms(s):
    tokens = set(re.findall(r"\b[a-z]{3,}\b", s)) - STOP
    return {
        w[:-1]
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is"))
        else w
        for w in tokens
    }


def sensitivity():
    rng = np.random.default_rng(SEED)
    trials = 10000
    rows = []
    nulls = {}
    audit = []
    terms = names.map(nameterms)
    for col, cat in enumerate(C.classes_):
        ii = np.flatnonzero(X[:, col])
        n = len(ii)
        counts = Counter(t for group in terms.iloc[ii] for t in group)
        for word, m in sorted(counts.items()):
            if m < 30 or n - m < 100:
                continue
            take = terms.iloc[ii].map(lambda words: word in words).to_numpy()
            assert m == take.sum()
            if cat == "TRANSPORTATION" and word == "bicycle":
                assert np.array_equal(
                    take, names.iloc[ii].str.contains(r"\bbicycles?\b").to_numpy()
                )
            audit.extend((cat, word, d.recall_number.iloc[i]) for i in ii[take])
            for j, h in enumerate(H):
                if h == "OTHER":
                    continue
                total = int(Y[ii, j].sum())
                removed = int(Y[ii[take], j].sum())
                p0 = Y[:, j].mean()
                p = total / n
                q = (total - removed) / (n - m)
                # Exact integer statistic avoids rounding at equality.
                dev = abs(n * removed - m * total)
                sample = rng.hypergeometric(total, n - total, m, size=trials)
                tail = (abs(n * sample - m * total) >= dev).sum()
                support = np.arange(max(0, m + total - n), min(total, m) + 1)
                extreme = support[abs(n * support - m * total) >= dev]
                exact = min(1.0, hypergeom.pmf(extreme, n, total, m).sum())
                before = total >= 30 and p >= 0.2 and p > p0
                after = total - removed >= 30 and q >= 0.2 and q > p0
                rows.append(
                    dict(
                        category=cat,
                        term=word,
                        hazard=h,
                        n=n,
                        m=m,
                        total=total,
                        removed=removed,
                        conf=p,
                        after=q,
                        delta=q - p,
                        sensitivity=abs(q - p),
                        lift=p / p0,
                        lift_after=q / p0,
                        screen_before=before,
                        screen_after=after,
                        p_mc=(1 + tail) / (trials + 1),
                        p_exact=exact,
                    )
                )
                if (
                    cat == "TRANSPORTATION"
                    and word == "bicycle"
                    and h in ("FALLING", "FIRE")
                ):
                    nulls[h] = (total - sample) / (n - m)
                if (cat, word, h) in [
                    ("CLOTHING_ACCESSORIES", "pajama", "BURN"),
                    ("TOOLS_HARDWARE", "saw", "IMPACT"),
                ]:
                    nulls[word] = (total - sample) / (n - m)
    r = pd.DataFrame(rows).sort_values("p_exact")
    r["holm"] = np.minimum(
        1, np.maximum.accumulate(r.p_exact.to_numpy() * np.arange(len(r), 0, -1))
    )
    r["change"] = r.screen_before != r.screen_after
    r = r.sort_values("sensitivity", ascending=False)
    save(r, "sensitivity")
    save(r.drop_duplicates("category"), "sensitivity_leaders")
    save(nulls, "removal_draws")
    save(pd.DataFrame(audit, columns=["category", "term", "id"]), "subgroup_ids")
    print(r.drop_duplicates("category").to_string(index=False))
    print(
        "Pairs, tests, significant, flips, significant flips:",
        len(r) // 10,
        len(r),
        sum(r.holm < 0.05),
        sum(r.change),
        sum(r.change & (r.holm < 0.05)),
    )
