"""Recompute Section IV from the published poses or rerun the test simulations."""
import argparse
import csv
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "test-scripts"))

import evaluate_classification
import hyperparameter_tuning
import plot_training_size
import size_test_grasps
import training_size
from experiment_data import DATA, OUTPUT_ROOT


def compare_results():
    """Compare each generated table with the reference, ignoring line endings."""
    reference = BASE / "results"
    files = sorted(reference.glob("*/*.csv"))
    if len(files) != 15:
        raise FileNotFoundError("Expected 15 reference tables under results/")
    differences = []
    for original in files:
        name = original.relative_to(reference)
        with (
            original.open(encoding="utf-8", newline="") as ref,
            (OUTPUT_ROOT / name).open(encoding="utf-8", newline="") as new,
        ):
            if list(csv.reader(ref)) != list(csv.reader(new)):
                differences.append(str(name))
    if differences:
        raise SystemExit("Results differ from the reference in: " + ", ".join(differences))
    print(f"All {len(files)} Section IV tables match the reference.")


def main():
    """Run the three experiments in dependency order, then check their outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true",
                        help="Repeat the PyBullet test trials instead of using recorded poses.")
    args = parser.parse_args()
    print("1/3  Classifier comparison and balanced test", flush=True)
    evaluate_classification.main(simulate=args.simulate)
    print("2/3  Hyperparameter tuning and paired test", flush=True)
    hyperparameter_tuning.main()
    print("3/3  Training set size and Figure 5", flush=True)
    test_data = DATA / "test-grasps.csv"
    if args.simulate:
        size_test_grasps.main()
        test_data = size_test_grasps.OUT / "test-grasps.csv"
    training_size.main(test_data)
    plot_training_size.draw()
    print(f"Outputs: {OUTPUT_ROOT}")
    compare_results()


if __name__ == "__main__":
    main()
