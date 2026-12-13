"""Exported from Xuan Yiguo’s supplied analysis. Run via supplement/run_original.py."""
from IPython.display import display
import os
import re
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import chi2_contingency, fisher_exact, random_table
from sklearn.feature_extraction.text import TfidfVectorizer

TEXT_NAMES = {
    "product_name": "Product name",
    "visual_product_description": "Visual product description",
    "recall_description": "Recall description",
    "remedies": "Remedy text",
}
LABEL_NAMES = {
    "product_classification": "Product category",
    "hazard_classification": "Hazard label",
    "remedies_classification": "Remedy label",
}
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_SOURCE = os.environ.get("RECALL_MINILM_PATH", MODEL_ID)
PERMUTATIONS = 1999
SEED = 2026

project_dir = next((
    base for base in (Path.cwd(), Path.cwd().parent, Path.cwd() / "DM-project")
    if (base / "recall_audit/scripts/project_data.py").is_file()
), None)
if project_dir is None:
    raise FileNotFoundError("Start the notebook from the project, recall_audit, or their parent directory.")
sys.path.insert(0, str(project_dir / "recall_audit/scripts"))
from association_rules import category_hazard_rules, highlight_rules
from product_features import announcement_groups, embed_variants, normalized_official_names, product_text_variants
from project_data import load_notice_audit, load_notices

dataset = pd.DataFrame(load_notices())
summary, audit_rows = load_notice_audit()
ledger = pd.DataFrame(audit_rows)

assert dataset["recall_number"].is_unique
assert len(ledger) == summary["raw_rows"] and ledger["source_row"].is_unique
assert ledger["official_number"].notna().sum() == summary["mapped_rows"]

summary_columns = {
    "raw_rows": "Source rows",
    "repeated_source_id_groups": "Source ID groups with multiple rows",
    "mapped_rows": "Source rows matched to official notices",
    "unresolved_rows": "Source rows with ambiguous notice matches",
    "officially_identified_non_recall_rows": "Settlement news releases without a recall number",
    "corrected_announcements": "Reconciled official notices",
    "announcements_with_multiple_rows": "Notices that combine multiple source rows",
    "announcements_with_multiple_visual_descriptions": "Notices retaining multiple visual descriptions",
    "confirmed_split_source_groups": "Source ID groups split across official notices",
    "changed_internal_id_rows": "Rows assigned a different internal ID",
    "changed_date_rows": "Rows with a corrected date",
    "changed_quantity_rows": "Rows with a different count in the official notice",
    "quantity_unknown_announcements": "Notices without a comparable item count",
    "visible_remedy_label_disagreements": "Notices with different official and derived remedy labels",
}
display(pd.Series({caption: summary[key] for key, caption in summary_columns.items()}, name="Count").to_frame())

examples = ledger.loc[ledger["source_recall_number"].isin([607, 1177, 1412]), [
    "source_row", "source_recall_number", "source_recall_date", "official_number",
    "official_date", "official_url", "review_note",
]]
with pd.option_context("display.max_colwidth", 110):
    display(examples)
display(dataset.loc[dataset["recall_number"].eq("13-231"), [
    "recall_number", "source_rows", "visual_product_description",
]])

official_names = normalized_official_names(dataset)
name_sizes = official_names[official_names.ne("")].value_counts()
real_followup_words = r"\b(?:expand(?:s|ed|ing)?|expansion|re[- ]?announc\w+|re[- ]?issu\w+)\b"
marked_followup = dataset["official"].map(lambda item: item["title"]).str.contains(
    real_followup_words, flags=re.I, regex=True, na=False
)
display(pd.Series({
    "Official notices combining multiple source rows": summary["announcements_with_multiple_rows"],
    "Official product names with multiple notices": int(name_sizes.gt(1).sum()),
    "Notices in those same-name groups": int(name_sizes[name_sizes.gt(1)].sum()),
    "Titles mentioning expansion or reannouncement": int(marked_followup.sum()),
}, name="Count").to_frame())
sample_notices = dataset[dataset["recall_number"].isin(["08-073", "17-094", "21-116", "22-155"])]
display(sample_notices.assign(
    Official_product_name=sample_notices["official"].map(lambda item: item["product_name"]),
    Official_hazard_description=sample_notices["official"].map(lambda item: item["hazard_description"]),
    Split_group=announcement_groups(dataset).loc[sample_notices.index],
)[["recall_number", "recall_date", "Official_product_name", "Official_hazard_description", "Split_group"]])

pending = ledger.loc[
    ledger["official_number"].isna()
    & ledger["decision"].ne("official_settlement_without_recall_number")
].copy()
pending["Candidate notice numbers"] = pending["candidate_evidence"].map(
    lambda candidates: " / ".join(candidate["number"] for candidate in candidates)
)
with pd.option_context("display.max_rows", None):
    display(pending[["source_row", "source_recall_number", "source_product_name", "Candidate notice numbers"]])

from sklearn.preprocessing import MultiLabelBinarizer


def boolean_tags(column):
    encoder = MultiLabelBinarizer()
    return pd.DataFrame(encoder.fit_transform(column).astype(bool),
                        index=column.index, columns=encoder.classes_)


category_indicators = boolean_tags(dataset["product_classification"])
hazard_indicators = boolean_tags(dataset["hazard_classification"])
all_category_rules = category_hazard_rules(category_indicators, hazard_indicators)
priority_rules = highlight_rules(all_category_rules)
display(priority_rules.round(3))
print(f"Category–hazard pairs co-occurring in at least 30 notices: {len(all_category_rules)}.")

def holm(p_values):
    """Controls the family-wise error rate over the announced comparisons."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)), 1)
    return adjusted


def cat_cat(frame, left, right, rng):
    subset = frame[[left, right]].dropna()
    if subset.empty:
        raise ValueError(f"No paired single-label cases: {left}, {right}")
    table = pd.crosstab(subset[left], subset[right])
    counts = table.to_numpy()
    statistic, _, _, expected = chi2_contingency(counts, correction=False)
    simulated = random_table.rvs(counts.sum(axis=1), counts.sum(axis=0),
                                 size=PERMUTATIONS, random_state=rng)
    sim_stats = np.sum((simulated - expected) ** 2 / expected, axis=(1, 2))
    return {
        "N": len(subset),
        "Cramér V": np.sqrt(statistic / (len(subset) * (min(counts.shape) - 1))),
        "χ²": statistic,
        "Share of expected counts below 5": (expected < 5).mean(),
        "p": (1 + (sim_stats >= statistic - 1e-12).sum()) / (PERMUTATIONS + 1),
    }


labels_single = dataset[list(LABEL_NAMES)].apply(
    lambda column: column.map(lambda tags: tags[0] if len(tags) == 1 else np.nan)
)
cat_rng = np.random.default_rng(SEED)
cat_table = pd.DataFrame([
    {"Field 1": LABEL_NAMES[left], "Field 2": LABEL_NAMES[right], **cat_cat(labels_single, left, right, cat_rng)}
    for left, right in combinations(LABEL_NAMES, 2)
])
display(cat_table.round(5))

def label_indicators(frame, field):
    return pd.DataFrame(
        {tag: frame[field].map(lambda row: tag in row).astype(bool) for tag in sorted(set().union(*frame[field]))},
        index=frame.index,
    )


def label_pair_effects(frame):
    rows = []
    for left, right in combinations(LABEL_NAMES, 2):
        valid = frame.loc[frame[left].map(bool) & frame[right].map(bool)]
        left_ind = label_indicators(valid, left)
        right_ind = label_indicators(valid, right)
        n = len(valid)
        for a_label, b_label in product(left_ind, right_ind):
            x, y = left_ind[a_label], right_ind[b_label]
            same = int((x & y).sum())
            x_only, y_only = int(x.sum()) - same, int(y.sum()) - same
            neither = n - same - x_only - y_only
            a, b, c, d = map(float, (same, x_only, y_only, neither))
            denom = np.sqrt((a + b) * (a + c) * (b + d) * (c + d))
            if denom == 0:
                continue
            rows.append({
                "Field 1": LABEL_NAMES[left], "Label 1": a_label, "Field 2": LABEL_NAMES[right], "Label 2": b_label,
                "N": n, "Both labels": same, "Label 1 only": x_only, "Label 2 only": y_only,
                "φ": (a * d - b * c) / denom,
                "p": fisher_exact([[same, x_only], [y_only, neither]]).pvalue,
            })
    result = pd.DataFrame(rows)
    result["Holm p"] = holm(result["p"])
    result["Significant"] = result["Holm p"] < 0.05
    return result.sort_values("φ", key=np.abs, ascending=False).reset_index(drop=True)


indicator_table = label_pair_effects(dataset)
display(indicator_table.groupby(["Field 1", "Field 2"])["Significant"].agg(Comparisons="size", Significant_count="sum"))
with pd.option_context("display.max_rows", None):
    display(indicator_table.round({"φ": 4}).assign(
        p=indicator_table["p"].map("{:.3g}".format),
        **{"Holm p": indicator_table["Holm p"].map("{:.3g}".format)},
    ))

def encode_variants(frame, model_source):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(min(torch.get_num_threads(), 6))
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModel.from_pretrained(model_source, use_safetensors=True).eval()
    embeddings = {}
    with torch.inference_mode():
        for field in TEXT_NAMES:
            available = frame["text_variants"].map(lambda mapping: mapping[field])
            available = available[available.map(bool)]
            unique_texts = sorted(set().union(*available), key=lambda value: (len(value), value))
            blocks = []
            for start in range(0, len(unique_texts), 64):
                tokens = tokenizer(unique_texts[start:start + 64], max_length=256,
                                   truncation=True, padding=True, return_tensors="pt")
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                blocks.append(torch.nn.functional.normalize(vectors, dim=1).numpy())
            by_text = dict(zip(unique_texts, np.vstack(blocks), strict=True))
            merged = np.stack([np.mean([by_text[text] for text in variants], axis=0) for variants in available])
            merged /= np.linalg.norm(merged, axis=1, keepdims=True).clip(min=1e-12)
            embeddings[field] = pd.DataFrame(merged, index=available.index)
    return embeddings


semantic = encode_variants(dataset, MODEL_SOURCE)
display(pd.Series({TEXT_NAMES[field]: len(values) for field, values in semantic.items()}, name="Notices with encodable text"))

# Strata hold calendar periods fixed, or calendar period and a shared product tag set.
year = pd.to_datetime(dataset["recall_date"], errors="raise").dt.year
period = pd.cut(year, bins=[1999, 2004, 2009, 2014, 2019, 2024],
                labels=False, include_lowest=False)
product_group = dataset["product_classification"].map(lambda tags: "|".join(tags))


def group_positions(*keys):
    arrays = [np.asarray(key) for key in keys]
    return list(pd.DataFrame(dict(enumerate(arrays))).groupby(list(range(len(arrays))), sort=True).indices.values())


def other_rows(groups, n, rng, draws=30):
    alternatives = np.full((n, draws), -1, dtype=int)
    for positions in groups:
        size = len(positions)
        if size < 2:
            continue
        local = rng.integers(size - 1, size=(size, draws))
        local += local >= np.arange(size)[:, None]
        alternatives[positions] = positions[local]
    return alternatives


def paired_cosine(left, right):
    if hasattr(left, "multiply"):
        return np.asarray(left.multiply(right).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", left, right)


def paired_effect(left, right, alternatives):
    observed = paired_cosine(left, right)
    controls = np.stack([paired_cosine(left, right[positions])
                         for positions in alternatives.T], axis=0)
    delta = observed[None, :] - controls
    wins = np.mean((delta > 1e-6) + 0.5 * (np.abs(delta) <= 1e-6))
    return observed.mean(), controls.mean(), wins, 2 * wins - 1


def paired_permutation(left, right, groups, observed, rng):
    # Shuffle the right field as a block within each stratum.
    sums = np.zeros(PERMUTATIONS)
    for group in groups:
        scores = left[group] @ right[group].T
        positions = np.arange(len(group))
        scrambled = rng.permuted(np.broadcast_to(positions, (PERMUTATIONS, len(group))), axis=1)
        sums += scores[positions, scrambled].sum(axis=1, dtype=np.float64)
    return (1 + (sums / len(left) >= observed - 1e-8).sum()) / (PERMUTATIONS + 1)


def text_text_comparison():
    results = []
    rng = np.random.default_rng(SEED)
    for left_field, right_field in combinations(TEXT_NAMES, 2):
        valid = semantic[left_field].index.intersection(semantic[right_field].index)
        groups = group_positions(period.loc[valid], product_group.loc[valid])
        alternatives = other_rows(groups, len(valid), rng)
        keep = np.where((alternatives >= 0).all(axis=1))[0]
        valid = valid[keep]
        groups = group_positions(period.loc[valid], product_group.loc[valid])
        alternatives = other_rows(groups, len(valid), rng)
        left = semantic[left_field].loc[valid].to_numpy()
        right = semantic[right_field].loc[valid].to_numpy()
        observed, control, wins, r = paired_effect(left, right, alternatives)

        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english", sublinear_tf=True)
        values = pd.concat([dataset.loc[valid, left_field], dataset.loc[valid, right_field]], ignore_index=True)
        t = tfidf.fit_transform(values)
        _, _, lexical_wins, lexical_r = paired_effect(t[:len(valid)], t[len(valid):], alternatives)
        results.append({
            "Field 1": TEXT_NAMES[left_field], "Field 2": TEXT_NAMES[right_field], "N": len(valid),
            "Mean similarity of actual pairs": observed, "Random mean within category and period": control,
            "SBERT win rate": wins, "SBERT r": r, "TF-IDF win rate": lexical_wins, "TF-IDF r": lexical_r,
            "p": paired_permutation(left, right, groups, observed, rng),
        })
    return pd.DataFrame(results)


text_table = text_text_comparison()
display(text_table.round(5).sort_values("SBERT r", ascending=False))

def multivariate_r2(matrix, labels, groups, rng, permutations=PERMUTATIONS):
    # Decompose the variance of the centered embedding matrix by discrete label.
    codes, categories = pd.factorize(labels, sort=True)
    counts = np.bincount(codes, minlength=len(categories)).astype(float)
    if len(counts) < 2:
        raise ValueError("A categorical test needs at least two observed labels.")
    row_indices = np.arange(len(codes))
    ones = np.ones(len(codes), dtype=np.float32)
    centered = matrix - matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    total = (centered * centered).sum(dtype=np.float64)

    def compute(grouplabels):
        membership = csr_matrix((ones, (grouplabels, row_indices)), shape=(len(counts), len(codes)))
        sums = (membership @ centered).astype(np.float64)
        return float(np.sum(np.square(sums).sum(axis=1) / counts) / total)

    observed = compute(codes)
    scrambled = codes.copy()
    exceed = 0
    for _ in range(permutations):
        for positions in groups:
            scrambled[positions] = rng.permutation(codes[positions])
        exceed += compute(scrambled) >= observed - 1e-12
    return observed, (1 + exceed) / (permutations + 1)


def text_label_comparison():
    results = []
    rng = np.random.default_rng(SEED)
    for field, label in product(TEXT_NAMES, LABEL_NAMES):
        valid = semantic[field].index.intersection(labels_single[label].dropna().index)
        labels = labels_single.loc[valid, label]
        matrix = semantic[field].loc[valid].to_numpy()
        groups = group_positions(period.loc[valid])
        r2, p = multivariate_r2(matrix, labels, groups, rng)
        results.append({
            "Field 1": TEXT_NAMES[field], "Field 2": LABEL_NAMES[label], "N": len(valid),
            "SBERT R²": r2, "p": p,
        })
    return pd.DataFrame(results)


text_label_table = text_label_comparison()
display(text_label_table.round(5).sort_values("SBERT R²", ascending=False))

overall = pd.concat([
    cat_table[["Field 1", "Field 2", "N", "p", "Cramér V"]].rename(columns={"Cramér V": "Effect size"})
    .assign(Method="Category × category / Cramér V"),
    text_table[["Field 1", "Field 2", "N", "p", "SBERT r"]].rename(columns={"SBERT r": "Effect size"})
    .assign(Method="Text × text / paired r"),
    text_label_table[["Field 1", "Field 2", "N", "p", "SBERT R²"]].rename(columns={"SBERT R²": "Effect size"})
    .assign(Method="Text × category / R²"),
], ignore_index=True)
overall["Holm p"] = holm(overall["p"])
overall["Significant"] = overall["Holm p"] < 0.05
display(overall[["Field 1", "Field 2", "Method", "N", "Effect size", "p", "Holm p", "Significant"]].round(5))

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupShuffleSplit

product_fields = product_text_variants(dataset)
usable = product_fields["product_name"].map(bool) & product_fields["visual_product_description"].map(bool)
eligible_rows = dataset.index[usable].to_numpy()
cluster_input = {field: variants.loc[eligible_rows] for field, variants in product_fields.items()}
text_matrix = np.column_stack(list(embed_variants(cluster_input, MODEL_SOURCE).values()))
notice_groups = announcement_groups(dataset)
fit_idx, held_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED).split(
    text_matrix, groups=notice_groups.loc[eligible_rows]
))
fit_rows, held_rows = eligible_rows[fit_idx], eligible_rows[held_idx]
assert not set(notice_groups.loc[fit_rows]).intersection(notice_groups.loc[held_rows])
reducer = PCA(n_components=48, svd_solver="randomized", random_state=SEED)
fit_vectors = reducer.fit_transform(text_matrix[fit_idx])
held_vectors = reducer.transform(text_matrix[held_idx])

candidates = []
for k in (6, 9, 12, 15):
    fitted = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(fit_vectors)
    quality = silhouette_score(fit_vectors, fitted.labels_, sample_size=1500, random_state=SEED)
    candidates.append((quality, fitted))
quality, clusters = max(candidates, key=lambda option: option[0])
fit_groups = clusters.labels_ + 1
held_groups = clusters.predict(held_vectors) + 1
display(pd.DataFrame([{
    "Both text fields available": len(eligible_rows), "Clustering fit set": len(fit_rows),
    "Clustering holdout": len(held_rows), "Selected cluster count": clusters.n_clusters,
}]))
display(pd.DataFrame([{"Clusters": m.n_clusters, "Silhouette score": value}
                      for value, m in candidates]).round(3))

from io import BytesIO
from IPython.display import Image
import matplotlib.pyplot as plt

from sklearn.preprocessing import MultiLabelBinarizer

hazard_names = dict(zip(
    ("BURN", "CHOKING", "CRASH", "CUTS", "FALLING", "FIRE", "HEAT_RELATED_EXPLOSION",
     "IMPACT", "OTHER", "POISONING", "SAFETY_EQUIPMENT_MALFUNCTION"),
    ("Burn", "Choking", "Crash", "Cuts", "Fall", "Fire", "Heat-related explosion",
     "Impact", "Other", "Poisoning", "Safety equipment failure"),
))
hazard_encoder = MultiLabelBinarizer()
hazard_counts = hazard_encoder.fit_transform(dataset["hazard_classification"])
fit_hazards, held_hazards = hazard_counts[fit_rows], hazard_counts[held_rows]
fit_overall = fit_hazards.mean(axis=0)
held_overall = held_hazards.mean(axis=0)
centers = clusters.transform(fit_vectors)
examples, distribution_rows, row_keys = [], [], []
for group_id in range(1, clusters.n_clusters + 1):
    in_fit = fit_groups == group_id
    in_held = held_groups == group_id
    fit_counts = fit_hazards[in_fit].sum(axis=0)
    test_counts = held_hazards[in_held].sum(axis=0)
    eligible_hazards = np.flatnonzero(fit_counts >= 5)
    if not in_held.any() or not len(eligible_hazards):
        continue
    fit_rates = fit_counts / in_fit.sum()
    strongest = max(eligible_hazards, key=lambda h: fit_rates[h] - fit_overall[h])
    closest = np.flatnonzero(in_fit)
    closest = closest[np.argsort(centers[closest, group_id - 1], kind="stable")]
    names = dict.fromkeys(" ".join(product_fields["product_name"].loc[fit_rows[index]])
                          for index in closest)
    examples.append({
        "Cluster": group_id, "Example products": " / ".join(list(names)[:3]),
        "Overrepresented hazard label in fit set": hazard_names[hazard_encoder.classes_[strongest]],
        "All eligible notices": f"{fit_counts[strongest] + test_counts[strongest]}/{in_fit.sum() + in_held.sum()}",
        "Fit-set count": f"{fit_counts[strongest]}/{in_fit.sum()}",
        "Holdout count": f"{test_counts[strongest]}/{in_held.sum()}",
        "Within-cluster holdout share": test_counts[strongest] / in_held.sum(),
        "Overall holdout share": held_overall[strongest],
    })
    distribution_rows.append(test_counts / in_held.sum())
    row_keys.append(f"Group {group_id} (n={in_held.sum()})")

group_examples = pd.DataFrame(examples)
display(group_examples.round(3))
held_labels = labels_single.loc[held_rows].assign(
    group=held_groups,
    official_group=notice_groups.loc[held_rows],
).drop_duplicates("official_group")
rng = np.random.default_rng(SEED)
group_association = pd.DataFrame([
    {"Comparison": description, **cat_cat(held_labels, "group", column, rng)}
    for description, column in [("Product cluster vs. product category", "product_classification"),
                                ("Product cluster vs. hazard label", "hazard_classification")]
])
display(group_association.round(4))

joint = held_labels.dropna(subset=["product_classification", "hazard_classification"])
table = pd.crosstab(joint["group"], joint["hazard_classification"])
observed = table.to_numpy()
statistic, _, _, expected = chi2_contingency(observed, correction=False)
simulated = np.zeros((PERMUTATIONS, *observed.shape), dtype=int)
for _, block in joint.groupby("product_classification"):
    block_table = pd.crosstab(block["group"], block["hazard_classification"]).reindex(
        index=table.index, columns=table.columns, fill_value=0,
    ).to_numpy()
    simulated += random_table.rvs(block_table.sum(axis=1), block_table.sum(axis=0),
                                  size=PERMUTATIONS, random_state=rng)
draw_statistics = np.sum((simulated - expected) ** 2 / expected, axis=(1, 2))
within_category_p = (1 + (draw_statistics >= statistic - 1e-12).sum()) / (PERMUTATIONS + 1)
display(pd.DataFrame([{"Notices checked": len(joint), "Within-category permutation p": within_category_p}]))

matrix = np.vstack(distribution_rows)
fig, ax = plt.subplots(figsize=(11, 5))
image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(matrix.shape[1]), [hazard_names[h] for h in hazard_encoder.classes_],
              rotation=35, ha="right")
ax.set_yticks(range(len(row_keys)), row_keys)
ax.set_title("How often each hazard appears in held-out product groups")
fig.colorbar(image, ax=ax, label="Share of notices in each group")
fig.tight_layout()
plot_bytes = BytesIO()
fig.savefig(plot_bytes, format="png", dpi=135)
display(Image(data=plot_bytes.getvalue()))
plt.close(fig)
