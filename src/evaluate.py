"""Patient-level results of a trained model.

The decision threshold is chosen on validation and saved, then reused as is on test.

Usage:
    python src/evaluate.py                  # validation, also picks the threshold
    python src/evaluate.py --split test     # only once, at the very end
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset import HeartSounds
from model import MurmurCNN
from train import predict_recordings


def load_model(run: Path) -> MurmurCNN:
    model = MurmurCNN()
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    return model.eval()


def to_patients(recordings: pd.DataFrame) -> pd.DataFrame:
    return recordings.groupby("patient").agg(label=("patient_label", "first"), score=("score", "max"))


def pick_threshold(patients: pd.DataFrame, target_sensitivity: float) -> float:
    """Highest threshold that still catches the requested share of murmur patients."""
    positive = np.sort(patients.loc[patients["label"] == 1, "score"])[::-1]
    needed = int(np.ceil(target_sensitivity * len(positive) - 1e-9))
    return float(positive[needed - 1])


def compute(patients: pd.DataFrame, threshold: float) -> dict[str, float]:
    label, flagged = patients["label"] == 1, patients["score"] >= threshold
    return {
        "AUPRC": average_precision_score(patients["label"], patients["score"]),
        "AUROC": roc_auc_score(patients["label"], patients["score"]),
        "sensitivity": (flagged & label).sum() / label.sum(),
        "specificity": (~flagged & ~label).sum() / (~label).sum(),
    }


def confidence_intervals(patients: pd.DataFrame, threshold: float, repeats: int = 1000) -> pd.DataFrame:
    """95% bootstrap intervals: how much the numbers would move with other patients."""
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < repeats:
        sample = patients.iloc[rng.integers(len(patients), size=len(patients))]
        if sample["label"].nunique() == 2:
            draws.append(compute(sample, threshold))
    return pd.DataFrame(draws).quantile([0.025, 0.975])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--run", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--sensitivity", type=float, default=0.90, help="target when picking the threshold")
    args = parser.parse_args()

    dataset = HeartSounds(args.split, args.features)
    recordings = predict_recordings(load_model(args.run), DataLoader(dataset, 128), dataset.table, "cpu", args.split)
    recordings.to_csv(args.run / f"predictions_{args.split}.csv", index=False)
    patients = to_patients(recordings)

    threshold_file = args.run / "threshold.json"
    if args.split == "val":
        threshold = pick_threshold(patients, args.sensitivity)
        threshold_file.write_text(json.dumps({"threshold": threshold}))
    elif threshold_file.exists():
        threshold = json.loads(threshold_file.read_text())["threshold"]
    else:
        raise SystemExit("Run on validation first, to pick the threshold")

    values, intervals = compute(patients, threshold), confidence_intervals(patients, threshold)
    print(f"{args.split}: {len(patients)} patients, {int(patients['label'].sum())} with a murmur, "
          f"threshold {threshold:.3f}\n")
    for name, value in values.items():
        print(f"{name:12s} {value:.3f}   95% CI {intervals[name].iloc[0]:.3f} - {intervals[name].iloc[1]:.3f}")

    flagged = patients["score"] >= threshold
    print("\n              predicted yes   predicted no")
    for name, label in (("murmur", 1), ("no murmur", 0)):
        group = flagged[patients["label"] == label]
        print(f"{name:12s} {group.sum():14d} {(~group).sum():14d}")
    missed = patients[(patients["label"] == 1) & ~flagged].sort_values("score")
    print("\nMissed patients:", ", ".join(f"{p} ({s:.2f})" for p, s in missed["score"].items()) or "none")


if __name__ == "__main__":
    main()
