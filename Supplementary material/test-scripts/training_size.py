"""Measure precision, accuracy and selection rate at fixed training sizes."""
import csv

import numpy as np

from experiment_data import DATA, OUTPUT_ROOT, read_poses, read_runs
from model.learning import CLASSIFIERS
from size_test_grasps import SEED

OUT = OUTPUT_ROOT / "training-size"
SIZES = (40, 80, 120, 160, 200)
REPEATS = 10
METRICS = ("success_rate", "accuracy", "selection_rate", "unfiltered_success")


def save(name, rows):
    """Write a training-size table."""
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_test_data(runs, path):
    """Reject duplicate poses across the development and test sets."""
    seen = {tuple(row) for _, _, x, _ in runs.values() for row in x}
    test = {}
    for run, examples in read_poses(path, seed_base=SEED).items():
        if len(examples) != 400:
            raise ValueError("Expected 400 test cases per pair")
        x, y = zip(*examples)
        if any(key in seen for key in x) or len(set(x)) != len(x):
            raise ValueError("Overlapping test or training poses")
        seen.update(x)
        test[run] = np.asarray(x), np.asarray(y)
    return test


def subsets(run, y):
    """Yield nested, balanced subsets within each repeat."""
    # One class-balanced random ordering per repeat. Smaller sets are nested.
    for rep in range(REPEATS):
        seed = 51700 + 100 * run + rep
        rng = np.random.default_rng(seed)
        order = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
        for n in SIZES:
            if rep and n == len(y):
                continue  # Full data in ID order are identical on every repeat.
            indices = np.sort(np.concatenate([s[:n//2] for s in order]))
            if np.bincount(y[indices]).tolist() != [n//2, n//2]:
                raise ValueError("Expected equal counts for each outcome")
            yield n, rep + 1, seed, indices


def score(y, predicted):
    """Compute the confusion counts, precision and accuracy."""
    tp = int(np.sum((predicted == 1) & (y == 1)))
    fp = int(np.sum((predicted == 1) & (y == 0)))
    fn = int(np.sum((predicted == 0) & (y == 1)))
    tn = int(np.sum((predicted == 0) & (y == 0)))
    if tp + fp == 0:
        raise ValueError("No accepted grasps. Precision undefined.")
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, accepted=tp+fp, test_n=len(y),
                success_rate=tp/(tp+fp), accuracy=(tp+tn)/len(y),
                selection_rate=(tp+fp)/len(y), unfiltered_success=float(y.mean()))


def main(test_path=DATA / "test-grasps.csv"):
    """Evaluate balanced subsets on an independent sample of 1,600 grasps."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs = read_runs()
    test = load_test_data(runs, test_path)
    details, samples, pairs, averages = [], [], [], []
    for run, (hand, obj, x, y) in runs.items():
        tx, ty = test[run]
        for n, rep, seed, idx in subsets(run, y):
            key = dict(run=run, gripper=hand, object=obj, n=n, repeat=rep)
            samples.append(dict(**key, seed=seed, training_rows_1_based=" ".join(str(i+1) for i in idx)))
            for name, factory in CLASSIFIERS.items():
                # Use the application's preset pipelines without the GUI size check.
                model = factory().fit(x[idx], y[idx])
                prediction = model.predict(tx)
                details.append(dict(**key, model=name, **score(ty, prediction)))
        for name in CLASSIFIERS:
            for n in SIZES:
                subset = [r for r in details if r["run"] == run and r["model"] == name and r["n"] == n]
                means = {k: np.mean([r[k] for r in subset]) for k in METRICS}
                pairs.append(dict(run=run, gripper=hand, object=obj, model=name, n=n,
                                  fits=len(subset), **means))
        print(run, hand, obj, "base:", float(ty.mean()), flush=True)
    for name in CLASSIFIERS:
        for n in SIZES:
            group = [r for r in pairs if r["model"] == name and r["n"] == n]
            if len(group) != 4:
                raise ValueError("Expected four pair means")
            means = {k: np.mean([r[k] for r in group]) for k in METRICS}
            averages.append(dict(model=name, n=n, **means))
            print(name, n, *(round(100*v, 3) for v in means.values()))
    save("training-subsets.csv", samples)
    save("individual-results.csv", details)
    save("by-pair.csv", pairs)
    save("summary.csv", averages)


if __name__ == "__main__":
    main()
