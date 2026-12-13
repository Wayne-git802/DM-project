"""Main chronological comparison, separate from the group-purged ensemble test."""

from recall_project.classification import (
    BASE_SETTINGS,
    CATEGORY,
    _selection_key,
    model_table,
    top_labels,
)
from shared import save, write_table


def chronological(study, output):
    """Choose settings through 2018 and open later labels only for evaluation."""
    train = study.rows[study.years <= 2013]
    valid = study.rows[(study.years >= 2014) & (study.years <= 2018)]
    fit = study.rows[study.years <= 2018]
    later = study.rows[study.years >= 2019]
    assert len(fit) == 5109 and len(later) == 1528
    methods = ("Logistic regression", "XGBoost")
    grid = {**BASE_SETTINGS, "kNN": ()}
    options = study._base_candidates(train, study._features(train, valid), grid)

    def quality(scores):
        return _selection_key(study.labels[valid], scores)

    best = {m: max(grid[m], key=lambda k: quality(options[m, k])) for m in methods}

    def combine(scores, alpha):
        return (1 - alpha) * scores[methods[0], best[methods[0]]] + alpha * scores[
            methods[1], best[methods[1]]
        ]

    weight = max((0.25, 0.50, 0.75), key=lambda a: quality(combine(options, a)))
    selected = {m: (best[m],) for m in methods}
    selected["kNN"] = ()
    scores = study._base_candidates(fit, study._features(fit, later), selected)
    predictions = {
        CATEGORY: top_labels(study._category_scores(fit, later)),
        methods[0]: top_labels(scores[methods[0], best[methods[0]]]),
        "Selected vote": top_labels(combine(scores, weight)),
    }
    save(
        [{**best, "XGB weight": weight, "refit": len(fit), "test": len(later)}],
        "time_selection",
    )
    write_table(output, "time_models", model_table(study.labels[later], predictions))
