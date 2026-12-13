# Grasp experiments for Sections III and IV

Run these experiments from a copy of the **whole repository**. The scripts
reuse the classifier definitions in `model/learning.py`, the simulator in
`model/simulation.py` and the models in `assets/`. They run without opening
the desktop application, creating an account or reading a database.

## Reproduce Section IV

From the repository root, use Python 3.11 in the environment described in
the [project README](../README.md). If the application dependencies are
already installed, the first command is optional for Section IV.

```bash
python -m pip install -r "Supplementary material/requirements.txt"
python "Supplementary material/reproduce.py"
```

The default run trains the classifiers from scratch, repeats the grid
search, scores the recorded test poses and redraws Figure 5. It writes
new files under `Supplementary material/output/` and compares all 15
Section IV CSV tables with the originals in [results](results/). A successful
run ends with `All 15 Section IV tables match the reference.` Repeating the
command replaces generated outputs and leaves the reference data intact.

To repeat the **test simulations** in PyBullet as well, run the following
command instead. This takes longer and uses four worker processes for the
1,600 trials in Section IV.D. Both modes use the same 800 training records.

```bash
python "Supplementary material/reproduce.py" --simulate
```

The reference environment used Python 3.11, NumPy 2.4.6, scikit-learn 1.9.1,
Matplotlib 3.11.2 and PyBullet 3.2.5. Different simulation builds can change
individual poses or outcomes. The comparison checks each CSV cell, including
unrounded values. If a table differs, the script names the file and keeps
the new results for inspection.

## Data

| File | Records | Use |
| --- | ---: | --- |
| [grasps.csv](data/grasps.csv) | 800 | Four development sets, each with 100 successful and 100 failed grasps |
| [unseen-attempts.csv](data/unseen-attempts.csv) | 54 | All attempts for the balanced test, including the 14 surplus attempts |
| [test-grasps.csv](data/test-grasps.csv) | 1,600 | 400 independent trials per pair with no class balancing |

Each row records the run, gripper and object. The six features are the
gripper's position (`x`, `y`, `z` in metres) and orientation (`roll`, `pitch`,
`yaw` in radians) relative to the object just before finger closure.
The lift test supplies `label` (1 for success, 0 for failure). Only these six
pose values enter the classifier. The test CSVs also record the sampling
seed and trial number.

Rows in each development set retain the original collection order. The
one-based row numbers in the split and subset tables refer to that order
**within a run**. Sorting the input changes the experiments.

| Run | Gripper | Object |
| ---: | --- | --- |
| 1 | PR2 | Cube |
| 2 | PR2 | Cylinder |
| 3 | Three-finger hand | Cylinder |
| 4 | Three-finger hand | Cube |

## Where to find the results

| Report | Reference files | What to check |
| --- | --- | --- |
| IV.A–B, Table III | [Comparison](results/tuning/comparison.csv), [splits](results/tuning/splits.csv), [grid](results/tuning/grid.csv) | Five stratified 160/40 splits per pair with seed 0. Each grid search uses five folds on the 160 training rows only. |
| IV.C, Tables IV–V | [Original models](results/classification/confusion.csv), [tuned models](results/tuning/confusion.csv), [final parameters](results/tuning/final_models.csv) | The first five successes and five failures per pair are retained. Both model sets score the same 40 grasps. |
| IV.D, Figure 5 | [By pair](results/training-size/by-pair.csv), [mean curves](results/training-size/summary.csv) | Training sizes of 40, 80, 120 and 160 use ten balanced subsets each. The full set of 200 is fitted once. |

The two holdout experiments use different seeds, 2026 plus the run number
for IV.C and 30400 plus the run number for IV.D. Neither holdout is used to
fit models or choose parameters. The original and tuned models classified
30 and 31 of the 40 balanced cases correctly.

In IV.D, `success_rate` measures the fraction of accepted grasps that held
(TP divided by TP + FP). Average the repeats within each pair first, then
give each pair equal weight. At 200 training examples per pair, random
forest averaged 71.7% compared with 50.6% for unfiltered sampling.
The regenerated chart is in `output/training-size/success-vs-size.pdf`.

## Optional Section III checks and figures

Run these commands from the repository root. The plotting scripts for
Figures 3 and 4 need Pillow and ReportLab from the supplementary requirements.

```bash
python "Supplementary material/test-scripts/sampling_check.py"
python "Supplementary material/test-scripts/plot_samples.py"
python "Supplementary material/test-scripts/capture_execution.py"
python "Supplementary material/test-scripts/plot_execution.py"
python "Supplementary material/test-scripts/check_scaling.py"
```

- Figure 3 uses 200 noisy targets, paired with centred targets at the same
  orientations (seed 42). The reference run had 44 and 52 successes,
  respectively. See [sampling-check.csv](results/sampling-check.csv).
- Figure 4 replays noisy trial 142. The scripts save the camera frames and
  generate `output/grasp-execution.pdf` alongside `output/grasp-samples.pdf`.
- The [scaling check](results/scaling-check.csv) compares raw and standardised
  features on ten repetitions of five-fold cross-validation. It is separate
  from the five 80/20 splits used in Table III.
