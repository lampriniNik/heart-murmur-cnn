"""Average several trained models and compare them with each one alone.

Usage:
    python src/ensemble.py                  # validation, also picks the threshold
    python src/ensemble.py --split test     # only once, at the very end
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from dataset import HeartSounds
from evaluate import compute, confidence_intervals, load_model, pick_threshold, to_patients
from train import predict_recordings

RUNS = ["baseline", "seed1", "seed2", "seed3", "seed4"]


def print_by_age(patients: pd.DataFrame, threshold: float, csv_path: Path) -> None:
    age = pd.read_csv(csv_path).set_index("Patient ID")["Age"].fillna("Unknown")
    healthy = patients[patients["label"] == 0]
    alarm = (healthy["score"] >= threshold).groupby(healthy.index.map(age))
    table = alarm.agg(patients="size", false_alarms="sum", rate="mean").round(2)
    table.index.name = "age"
    print("\nFalse alarms by age, patients without a murmur")
    print(table.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder that holds the trained models")
    parser.add_argument("--names", nargs="+", default=RUNS)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--sensitivity", type=float, default=0.90, help="target when picking the thresholds")
    args = parser.parse_args()

    dataset = HeartSounds(args.split, args.features)
    loader = DataLoader(dataset, 128)
    predictions = {name: predict_recordings(load_model(args.runs / name), loader, dataset.table, "cpu", name)
                   for name in args.names}
    average = sum(p["score"] for p in predictions.values()) / len(predictions)
    predictions["ensemble"] = next(iter(predictions.values())).assign(score=average)
    patients = {name: to_patients(p) for name, p in predictions.items()}

    out = args.runs / "ensemble"
    out.mkdir(parents=True, exist_ok=True)
    threshold_file = out / "thresholds.json"
    if args.split == "val":
        thresholds = {name: pick_threshold(p, args.sensitivity) for name, p in patients.items()}
        threshold_file.write_text(json.dumps(thresholds, indent=2))
    elif threshold_file.exists():
        thresholds = json.loads(threshold_file.read_text())
    else:
        raise SystemExit("Run on validation first, to pick the thresholds")
    predictions["ensemble"].to_csv(out / f"predictions_{args.split}.csv", index=False)

    final, threshold = patients["ensemble"], thresholds["ensemble"]
    print(f"{args.split}: {len(final)} patients, {int(final['label'].sum())} with a murmur\n")
    print(f"{'model':10s} {'AUPRC':>6s} {'AUROC':>6s} {'sensitivity':>12s} {'specificity':>12s} {'false alarms':>13s}")
    for name, p in patients.items():
        m = compute(p, thresholds[name])
        alarms = int(((p["label"] == 0) & (p["score"] >= thresholds[name])).sum())
        print(f"{name:10s} {m['AUPRC']:6.3f} {m['AUROC']:6.3f} {m['sensitivity']:12.3f} {m['specificity']:12.3f} {alarms:13d}")

    print(f"\nEnsemble, 95% intervals (threshold {threshold:.3f})")
    for name, interval in confidence_intervals(final, threshold).items():
        print(f"{name:12s} {interval.iloc[0]:.3f} - {interval.iloc[1]:.3f}")

    missed = final[(final["label"] == 1) & (final["score"] < threshold)].sort_values("score")
    print("\nMissed patients:", ", ".join(f"{p} ({s:.2f})" for p, s in missed["score"].items()) or "none")
    print_by_age(final, threshold, sorted(args.data.rglob("training_data.csv"))[0])


if __name__ == "__main__":
    main()
