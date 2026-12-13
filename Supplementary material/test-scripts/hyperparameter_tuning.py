"""Nested grid searches for Section IV, using the same splits as the preset run."""
import csv
import json

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit

from experiment_data import OUTPUT_ROOT
from evaluate_classification import (
    CLASSIFIERS, FEATURES, N_SPLITS, SPLIT_SEED, read_runs,
    OUTPUT as REFERENCE,
)

OUT = OUTPUT_ROOT / "tuning"
GRIDS = {
    "Random forest": {"n_estimators": [50, 100, 200, 300]},
    "SVM": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]},
    "k-nearest neighbours": {"kneighborsclassifier__n_neighbors": [3, 5, 7, 9, 11]},
}


def read(path):
    """Load experiment rows in file order."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    """Write a result table with its column names."""
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def params(values):
    """Format parameter choices for the output CSV."""
    return json.dumps({k.split("__")[-1]: v for k, v in values.items()}, sort_keys=True)


def tune(name, x, y, metadata, grid_log):
    """Log inner scores and refit the best configuration."""
    # Always refit the winning pipeline from scratch. Scaling is inside the pipeline.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    search = GridSearchCV(CLASSIFIERS[name](), GRIDS[name], cv=cv, scoring="accuracy",
                          refit=True, error_score="raise", n_jobs=1)
    search.fit(x, y)
    results = search.cv_results_
    for idx, config in enumerate(results["params"]):
        folds = {f"fold_{i+1}": results[f"split{i}_test_score"][idx] for i in range(5)}
        grid_log.append(dict(**metadata, params=params(config), **folds,
                             mean=results["mean_test_score"][idx],
                             selected=int(idx == search.best_index_)))
    return search


def select(runs):
    """Compare grid search with presets on matching splits."""
    reference = {(int(r["run"]), r["model"], int(r["split"])): r
                 for r in read(REFERENCE / "splits.csv")}
    outer, summary, grid_log, final, models = [], [], [], [], {}
    for run, (hand, obj, x, y) in runs.items():
        info = dict(run=run, gripper=hand, object=obj)
        cv = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=0.2, random_state=SPLIT_SEED)
        splits = list(cv.split(x, y))
        totals = {}
        for name in GRIDS:
            raw, tuned = [], []
            for number, (train, test) in enumerate(splits, 1):
                ref = reference[run, name, number]
                test_ids = " ".join(str(i+1) for i in test)
                if (test_ids != ref["test_rows_1_based"] or len(train) != 160 or
                        np.intersect1d(train, test).size or np.bincount(y[test]).tolist() != [20, 20]):
                    raise ValueError("Unexpected outer partition")
                meta = dict(**info, model=name, split=number)
                search = tune(name, x[train], y[train], meta, grid_log)
                estimate = search.predict(x[test])
                baseline = CLASSIFIERS[name]().fit(x[train], y[train]).predict(x[test])
                a = int(np.sum(baseline == y[test]))
                b = int(np.sum(estimate == y[test]))
                if a != int(ref["correct"]):
                    raise ValueError("Baseline did not reproduce")
                raw.append(a)
                tuned.append(b)
                outer.append(dict(**meta, params=params(search.best_params_),
                                  inner_accuracy=search.best_score_, preset_correct=a,
                                  tuned_correct=b, total=len(test), preset_accuracy=a/len(test),
                                  tuned_accuracy=b/len(test), test_rows_1_based=test_ids))
            totals[name] = sum(tuned)
            denom = N_SPLITS * 40
            summary.append(dict(**info, model=name, preset=sum(raw)/denom,
                                tuned=sum(tuned)/denom, delta_pp=(sum(tuned)-sum(raw))*100/denom))
            print(run, name, raw, tuned, flush=True)
        # Equal split sizes. In a tie, follow the order of GRIDS.
        best = max(totals, key=totals.get)
        full = tune(best, x, y, dict(**info, model=best, split="full"), grid_log)
        models[run] = (best, full.best_estimator_)
        final.append(dict(**info, model=best, params=params(full.best_params_),
                          training_size=len(y), inner_accuracy=full.best_score_))
        print("Frozen:", final[-1], flush=True)
    write("grid.csv", grid_log)
    write("splits.csv", outer)
    write("comparison.csv", summary)
    write("final_models.csv", final)
    return models


def evaluate_frozen(runs, models):
    """Score the fixed models on the retained trials from the baseline run."""
    # Only now open the separate holdout file. No fitting or selection below.
    records = read(REFERENCE / "unseen.csv")
    seen = {tuple(v) for _, _, x, _ in runs.values() for v in x}
    details, summary = [], []
    for run, (name, model) in models.items():
        trials = [t for t in records if int(t["run"]) == run]
        if len(trials) != 10:
            raise ValueError("Expected ten held-out grasps per pair")
        x = np.array([[float(t[f]) for f in FEATURES] for t in trials])
        for v in x:
            if tuple(v) in seen:
                raise ValueError("Duplicate held-out features")
            seen.add(tuple(v))
        pred = model.predict(x)
        actual = [int(t["actual"]) for t in trials]
        if np.bincount(actual).tolist() != [5, 5]:
            raise ValueError("Test labels must be balanced")
        for t, guess in zip(trials, pred):
            details.append(dict(run=run, seed=t["seed"], attempt=t["attempt"],
                                actual=t["actual"], preset_model=t["model"], preset=t["predicted"],
                                tuned_model=name, tuned=guess))
        tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
        summary.append(dict(run=run, gripper=runs[run][0], object=runs[run][1], model=name,
                            TN=tn, FP=fp, FN=fn, TP=tp, accuracy=(tn+tp)/len(trials)))
        print("Held out:", run, name, tn, fp, fn, tp)
    write("unseen.csv", details)
    write("confusion.csv", summary)


def main():
    """Tune on development rows, then score the same held-out grasps."""
    datasets = read_runs()
    frozen = select(datasets)
    evaluate_frozen(datasets, frozen)


if __name__ == "__main__":
    main()
