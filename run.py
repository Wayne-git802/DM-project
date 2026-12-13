"""Run the study in paper order. All outputs use the package directory."""

import os

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def run(task):
    from labels import check
    from report_checks import summarize

    os.environ.setdefault("MPLBACKEND", "Agg")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    if task == "report":
        check(ROOT, out / "prediction_ranks.csv")
        summarize(ROOT)
        return
    from threadpoolctl import threadpool_limits

    from adaptive import adaptive, allocation
    from baseline import association_analysis, audit_data, classroom
    from cluster_control import compare
    from models import ensemble_analysis, prediction_analysis
    from recall_project.classification import HazardStudy
    from recall_project.clustering import analyze_clusters
    from search import design_cases, retrieval, retrieval_analysis
    from shared import d
    from subgroups import sensitivity
    from time_test import chronological
    from verify import verify

    study = HazardStudy(d)
    with threadpool_limits(limits=1):
        if task in ("baseline", "all"):
            print(
                "4–5 | Data, Apriori, grouped classroom classifiers and binary K-means"
            )
            audit_data(d, study, out)
            association_analysis(d, study, out)
            classroom(study, d)
            compare("binary")
        if task in ("extensions", "all"):
            print("6.1–6.2 | Subgroup checks")
            sensitivity()
            print("6.3–6.6 | Matched classifiers and nested ensembles")
            predictions = prediction_analysis(d, study, out)
            ensemble_analysis(study, predictions, out)
            chronological(study, out)
            print("6.7 | Adaptive list selection")
            adaptive()
            allocation()
        if task in ("retrieval", "extensions", "all"):
            print("6.8–7 | Semantic grouping, retrieval and component evidence")
            compare("semantic")
            clusters = analyze_clusters(d, return_assignments=True)
            retrieval(clusters)
            retrieval_analysis(d, study, out, clusters)
            design_cases(d, out)
        if task in ("verify", "extensions", "all"):
            check(ROOT, out / "prediction_ranks.csv")
            verify()
            if task in ("verify", "all"):
                summarize(ROOT)
        if task in ("figures", "all"):
            import course_figures
            import figures

            course_figures.removal()
            course_figures.budgets(study)
            course_figures.inputs()
            figures.sensitivity()
            figures.adaptive()
            figures.report_label_recall()
            figures.report_list_size()
            figures.retrieval()
    print("Completed", task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        nargs="?",
        default="all",
        choices=[
            "baseline",
            "retrieval",
            "extensions",
            "verify",
            "report",
            "figures",
            "all",
        ],
    )
    run(parser.parse_args().task)
