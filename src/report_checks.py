"""Cross-check the report from saved outputs, without importing the ML stack."""

import csv


def summarize(root):
    folder = root / "results"
    summary = []

    def read(name):
        with (folder / (name + ".csv")).open(
            encoding="utf-8-sig", newline=""
        ) as source:
            return list(csv.DictReader(source))

    def record(section, measure, value, file):
        summary.append([section, measure, value, file + ".csv"])

    rules = read("02_screened_rules")
    chosen = [r for r in rules if r["代表"] == "是"]
    assert len({r["Product category"] for r in chosen}) == len(chosen)
    assert all(
        float(r["Lift"]) > 1
        and float(r["Category share"]) >= 0.20
        and int(r["Joint notices"]) >= 30
        and r["Hazard label"] != "OTHER"
        for r in rules
    )
    assert all(
        float(r["Lift"])
        == max(
            float(s["Lift"])
            for s in rules
            if s["Product category"] == r["Product category"]
        )
        for r in chosen
    )
    record("5.1", "Passing rules", len(rules), "02_screened_rules")
    record("5.1", "Category representatives", len(chosen), "02_screened_rules")
    record(
        "5.2",
        "Random removals retaining both rules",
        read("rule_retention")[0]["preserved"],
        "rule_retention",
    )
    for r in read("baseline_budget"):
        record("5.3", r["method"] + " hits at " + r["K"], r["hits"], "baseline_budget")
    for r in read("baseline_models"):
        record("5.4", r[""] + " rerun hits", r["Hits"], "baseline_models")

    tests = read("sensitivity")
    changed = [r for r in tests if r["screen_before"] != r["screen_after"]]
    for name, value in [
        ("Tests", len(tests)),
        ("Holm below 0.05", sum(float(r["holm"]) < 0.05 for r in tests)),
        ("Eligibility changes", len(changed)),
        ("Changes passing Holm", sum(float(r["holm"]) < 0.05 for r in changed)),
    ]:
        record("6.1", name, value, "sensitivity")

    for r in read("03_grouped_predictions"):
        if r[""] in ("Logistic regression", "XGBoost", "Soft vote 75/25"):
            record("6.3", r[""] + " rerun hits", r["Hits"], "03_grouped_predictions")
    predictions = read("adaptive_predictions")
    ids = {r["id"] for r in predictions}
    assert len(ids) == len(predictions) == 6637
    for r in read("adaptive"):
        if r["method"] == "Adaptive":
            assert int(r["hits"]) == sum(
                p["adaptive_hit"] == "True" for p in predictions
            )
            assert int(r["total"]) == sum(int(p["k"]) for p in predictions)
        record("6.7", r["method"] + " hits", r["hits"], "adaptive")
        record("6.7", r["method"] + " label checks", r["total"], "adaptive")

    notices = read("retrieval_audit")
    assert len({r["id"] for r in notices}) == len(notices) == 725
    relevant = {r["id"] for r in notices if r["fall"] == "True"}
    assert len(relevant) == 160
    for r in read("retrieval"):
        key = r["scope"] + "_" + r["method"]
        selected = {row["id"] for row in notices if row[key] == "True"}
        assert len(selected) == int(r["read"]) and len(selected & relevant) == int(
            r["falls"]
        )
        record(
            "6.9",
            key + " falls / read",
            str(r["falls"]) + " of " + r["read"],
            "retrieval",
        )
    for method in ("binary", "semantic"):
        data = read(method + "_memberships")
        assert len(data) == 6413
        reviewed = {r["id"] for r in data if r[method + "_fixed"] == "True"}
        assert len(reviewed) == 248 and reviewed <= {r["id"] for r in notices}
        n = len(reviewed & relevant)
        entry = next(
            r
            for r in read(method + "_control")
            if r["sample"] == "keyword then centroid"
        )
        assert n == int(entry["falls"])
        record("6.9", method + " center, falls at 248", n, method + "_control")
    with (folder / "report_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as dest:
        writer = csv.writer(dest)
        writer.writerow(["section", "measure", "rerun_value", "source_file"])
        writer.writerows(summary)
    print(
        f"Checked {len(rules)} rules, {len(tests)} subgroup tests, {len(ids):,} predictions and {len(notices)} retrieval records."
    )
