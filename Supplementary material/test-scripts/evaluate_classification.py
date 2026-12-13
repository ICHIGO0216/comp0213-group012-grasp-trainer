"""Section IV: repeated holdout selection followed by balanced PyBullet tests."""
import argparse
import csv
from contextlib import nullcontext

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit

from experiment_data import (DATA, FEATURES, GRIPPERS, OBJECTS, OUTPUT_ROOT,
                             read_poses, read_runs)
from model.learning import CLASSIFIERS
from model.simulation import GraspSampler, GraspSimulator

OUTPUT = OUTPUT_ROOT / "classification"
N_SPLITS = 5
SPLIT_SEED = 0
SAMPLING_SEED = 2026
PER_OUTCOME = 5


def save(name, fields, rows):
    """Write one table of predictions or split scores."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def select_models(runs):
    """Use the same stratified splits for each classifier and refit the winner."""
    split_rows, scores, models = [], [], {}
    for run, (hand, obj, x, y) in runs.items():
        cv = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=0.2, random_state=SPLIT_SEED)
        splits = list(cv.split(x, y))
        totals = {}
        for name, factory in CLASSIFIERS.items():
            correct = []
            for index, (train, test) in enumerate(splits, 1):
                assert not np.intersect1d(train, test).size
                assert np.bincount(y[test]).tolist() == [20, 20]
                model = factory().fit(x[train], y[train])
                count = int((model.predict(x[test]) == y[test]).sum())
                correct.append(count)
                split_rows.append([run, hand, obj, name, index, count, len(test),
                                   count / len(test), " ".join(str(i+1) for i in test)])
            totals[name] = sum(correct)
        # Equal holdout sizes. Ties follow the order in model.learning.CLASSIFIERS.
        best = max(totals, key=totals.get)
        means = [totals[name] / (40 * N_SPLITS) for name in CLASSIFIERS]
        scores.append([run, hand, obj, *means, best])
        print(run, hand, obj, dict(zip(CLASSIFIERS, means)), best, flush=True)
        models[run] = (best, CLASSIFIERS[best]().fit(x, y))
    save("splits.csv", ["run", "gripper", "object", "model", "split", "correct", "total",
                        "accuracy", "test_rows_1_based"], split_rows)
    save("selection.csv", ["run", "gripper", "object", *CLASSIFIERS, "selected"], scores)
    return models


def test_unseen(runs, models, simulate=False):
    """Score frozen classifiers on recorded attempts or repeat the lift tests."""
    if not simulate:
        records = read_poses(DATA / "unseen-attempts.csv", seed_base=SAMPLING_SEED)
    training = {tuple(row) for _, _, x, _ in runs.values() for row in x}
    seen, attempts, metrics = set(), [], []
    for run, (hand, obj, _, _) in runs.items():
        name, model = models[run]
        seed = SAMPLING_SEED + run
        if simulate:
            target = OBJECTS[obj]()
            sampler = GraspSampler(target, seed=seed)
            context = GraspSimulator(GRIPPERS[hand](), target)
            limit = 1000
        else:
            context = nullcontext()
            limit = len(records[run])
        counts = [0, 0]
        actual, predictions = [], []
        with context as sim:
            for attempt in range(1, limit + 1):
                if simulate:
                    features = sim.approach(sampler.sample())
                else:
                    features = records[run][attempt - 1][0]
                key = tuple(features)
                if key in training or key in seen:
                    raise RuntimeError("Unexpected duplicate feature vector")
                seen.add(key)
                prediction = int(model.predict([features])[0])
                if simulate:
                    label = int(sim.grasp_and_lift())
                else:
                    label = records[run][attempt - 1][1]
                keep = counts[label] < PER_OUTCOME
                attempts.append([run, hand, obj, name, seed, attempt, *features,
                                 prediction, label, int(keep)])
                if keep:
                    counts[label] += 1
                    actual.append(label)
                    predictions.append(prediction)
                if min(counts) == PER_OUTCOME:
                    break
            else:
                raise RuntimeError("Unable to collect enough examples of each outcome")
        tn, fp, fn, tp = confusion_matrix(actual, predictions, labels=[0, 1]).ravel()
        metrics.append([run, hand, obj, name, tn, fp, fn, tp, (tp+tn)/len(actual)])
        print(metrics[-1], 'attempts:', attempt, flush=True)
    fields = ["run", "gripper", "object", "model", "seed", "attempt", *FEATURES,
              "predicted", "actual", "retained"]
    save("attempts.csv", fields, attempts)
    save("unseen.csv", fields, [r for r in attempts if r[-1]])
    save("confusion.csv", ["run", "gripper", "object", "model", "TN", "FP", "FN", "TP",
                           "accuracy"], metrics)
    print("Totals (TN FP FN TP)", np.sum([r[4:8] for r in metrics], axis=0))


def main(simulate=False):
    """Run the outer splits and the ten-grasp test for each pair."""
    runs = read_runs()
    selected = select_models(runs)
    test_unseen(runs, selected, simulate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true",
                        help="Repeat the holdout trials in PyBullet.")
    main(parser.parse_args().simulate)
