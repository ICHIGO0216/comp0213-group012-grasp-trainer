"""Compare noisy and centred grasp targets at 200 matching orientations."""

import csv
from experiment_data import OUTPUT_ROOT

from model.simulation import (Cube, GraspSampler, GraspSimulator,
                              ThreeFingerGripper, z_axis)

SEED = 42
PAIRS = 200
OUTPUT = OUTPUT_ROOT / "sampling-check.csv"
COLUMNS = (
    "id", "x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw",
    "axis_x", "axis_y", "axis_z", "success_with_noise", "success_centred",
)


def main():
    """Execute noisy and centred targets at matched orientations."""
    cube = Cube()
    sampler = GraspSampler(cube, seed=SEED)
    rows = []
    with GraspSimulator(ThreeFingerGripper(), cube) as simulator:
        for index in range(1, PAIRS + 1):
            target, orientation = sampler.sample()
            # Each execute resets the simulation. Only the target position changes.
            _, noisy = simulator.execute((target, orientation))
            _, centred = simulator.execute((cube.centre, orientation))
            offset_mm = (target - cube.centre) * 1000
            rows.append((index, *offset_mm, *orientation, *z_axis(orientation),
                         int(noisy), int(centred)))
            if index % 50 == 0:
                print(f"Completed {index}/{PAIRS} pairs", flush=True)

    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    for name, column in (("Noisy", -2), ("Centred", -1)):
        successes = sum(row[column] for row in rows)
        print(f"{name}: {successes}/{PAIRS} successful ({successes / PAIRS:.1%})")
    print(OUTPUT)


if __name__ == "__main__":
    main()
