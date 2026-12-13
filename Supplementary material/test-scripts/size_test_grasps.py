"""Generate independent, unbalanced PyBullet trials for the training-size experiment."""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from experiment_data import FEATURES, GRIPPERS, OBJECTS, OUTPUT_ROOT, read_runs
from model.simulation import GraspSampler, GraspSimulator

OUT = OUTPUT_ROOT / "training-size"
COUNT = 400
SEED = 30400


def simulate(config):
    """Simulate all 400 attempts of one pair in an independent process."""
    run, hand, obj = config
    seed = SEED + run
    target = OBJECTS[obj]()
    sampler = GraspSampler(target, seed=seed)
    rows = []
    with GraspSimulator(GRIPPERS[hand](), target) as sim:
        for i in range(1, COUNT + 1):
            x = sim.approach(sampler.sample())
            y = int(sim.grasp_and_lift())
            rows.append([run, hand, obj, seed, i, *x, y])
            if i % 100 == 0:
                print(f"Run {run}: {i}/{COUNT} grasps", flush=True)
    return rows


def main():
    """Generate the unbalanced test data and check for duplicate poses."""
    runs = read_runs()
    seen = {tuple(x) for _, _, data, _ in runs.values() for x in data}
    previous = OUT.parent / "classification" / "attempts.csv"
    if previous.exists():
        with previous.open(newline="") as f:
            seen.update(tuple(float(r[c]) for c in FEATURES) for r in csv.DictReader(f))
    tasks = [(run, hand, obj) for run, (hand, obj, _, _) in runs.items()]
    with ProcessPoolExecutor(max_workers=4) as executor:
        batches = list(executor.map(simulate, tasks))
    for batch in batches:
        for row in batch:
            key = tuple(row[5:-1])
            if key in seen or not np.isfinite(key).all():
                raise ValueError("Duplicate or invalid pose")
            seen.add(key)
        print(batch[0][1:3], sum(t[-1] for t in batch), "successes out of", len(batch))
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "test-grasps.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "gripper", "object", "seed", "trial", *FEATURES, "label"])
        for batch in batches:
            w.writerows(batch)


if __name__ == "__main__":
    main()
