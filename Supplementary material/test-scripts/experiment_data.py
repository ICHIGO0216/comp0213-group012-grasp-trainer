"""Read only the public pose CSVs. All output paths are relative to this folder."""
import csv
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
OUTPUT_ROOT = BASE / "output"
sys.path.insert(0, str(BASE.parent))

from model.simulation import FEATURES, GRIPPERS, OBJECTS

PAIRS = {
    1: ("PR2 gripper", "Cube"),
    2: ("PR2 gripper", "Cylinder"),
    3: ("Three-finger hand", "Cylinder"),
    4: ("Three-finger hand", "Cube"),
}


def read_poses(path, seed_base=None):
    """Preserve CSV order and parse positions and angles at float64 precision."""
    fields = ["run", "gripper", "object"]
    if seed_base is not None:
        fields.extend(["seed", "trial"])
    fields.extend([*FEATURES, "label"])
    groups = {run: [] for run in PAIRS}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in reader:
            run = int(row["run"])
            if (None in row or PAIRS.get(run) != (row["gripper"], row["object"])
                    or row["label"] not in ("0", "1")):
                raise ValueError(f"Invalid pair or label at {path.name}:{reader.line_num}")
            pose = tuple(float(row[k]) for k in FEATURES)
            if not np.isfinite(pose).all():
                raise ValueError(f"Invalid pose at {path.name}:{reader.line_num}")
            if seed_base is not None:
                if (int(row["trial"]) != len(groups[run]) + 1
                        or int(row["seed"]) != seed_base + run):
                    raise ValueError(f"Trial sequence or seed error in {path.name}, run {run}")
            groups[run].append((pose, int(row["label"])))
    return groups


def read_runs():
    """Return the four balanced development sets, indexed by run number."""
    runs = {}
    for run, rows in read_poses(DATA / "grasps.csv").items():
        hand, obj = PAIRS[run]
        if hand not in GRIPPERS or obj not in OBJECTS:
            raise ValueError(f"Unsupported pair in run {run}")
        if len(rows) != 200 or sum(label for _, label in rows) != 100:
            raise ValueError(f"Run {run} requires 100 successes and 100 failures")
        x, y = zip(*rows)
        runs[run] = (hand, obj, np.asarray(x), np.asarray(y, dtype=int))
    return runs
