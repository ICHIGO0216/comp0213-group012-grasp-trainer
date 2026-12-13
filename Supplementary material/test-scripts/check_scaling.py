"""Compare the same validation folds with and without feature standardisation."""
import csv

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiment_data import OUTPUT_ROOT, read_runs

SEED = 0
FOLDS = 5
REPEATS = 10


def main():
    """Compare scaled and unscaled pipelines on the same folds."""
    runs = read_runs()
    x_all = np.vstack([x for _, _, x, _ in runs.values()])
    print('Pooled sample SD (x, y, z, roll, pitch, yaw):', x_all.std(axis=0, ddof=1))
    records = []
    for run, (_, _, x, y) in runs.items():
        cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
        splits = list(cv.split(x, y))
        for name, estimator in [('SVM', SVC()), ('k-NN', KNeighborsClassifier(5))]:
            raw = cross_val_score(estimator, x, y, cv=splits, scoring='accuracy')
            scaled = cross_val_score(make_pipeline(StandardScaler(), estimator), x, y,
                                     cv=splits, scoring='accuracy')
            for i, (a, b) in enumerate(zip(raw, scaled)):
                records.append((run, name, i // FOLDS + 1, i % FOLDS + 1, a, b))
            print(f'Run {run} {name}: {raw.mean():.3%} -> {scaled.mean():.3%}')
    for name in ('SVM', 'k-NN'):
        means = np.mean([row[-2:] for row in records if row[1] == name], axis=0)
        print(f'{name} mean (raw -> scaled): {means[0]:.3%} -> {means[1]:.3%}')
    output = OUTPUT_ROOT / 'scaling-check.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(['run', 'classifier', 'repeat', 'fold', 'raw_accuracy', 'scaled_accuracy'])
        writer.writerows(records)


if __name__ == '__main__':
    main()
