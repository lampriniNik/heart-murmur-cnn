"""Split CirCor patients into train / val / test and label every recording.

A patient is never in two splits. Some people were recorded in both screening
campaigns under two IDs ("Additional ID"), so linked IDs are kept together too.

Usage:
    python src/split.py        # writes splits/recordings.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def find_data_dir(root: Path) -> Path:
    matches = sorted(root.rglob("training_data.csv"))
    if not matches:
        raise SystemExit(f"training_data.csv not found under {root}/")
    return matches[0].parent


def load_patients(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, dtype=str)
    patients = pd.DataFrame({
        "patient": raw.iloc[:, 0].astype(int),
        "murmur": raw["Murmur"],
        "murmur_locations": raw["Murmur locations"].fillna(""),
    })
    # Both IDs of the same person map to the smaller one.
    other = pd.to_numeric(raw["Additional ID"], errors="coerce").fillna(patients["patient"]).astype(int)
    patients["person"] = np.minimum(patients["patient"], other)
    return patients


def assign_splits(patients: pd.DataFrame, seed: int) -> pd.Series:
    """Shuffle people with and without a murmur separately, so each split has the same ratio."""
    rng = np.random.default_rng(seed)
    has_murmur = patients["murmur"].eq("Present").groupby(patients["person"]).any()
    split_of = {}
    for value in (True, False):
        people = rng.permutation(has_murmur.index[has_murmur == value].to_numpy())
        train_end = round(FRACTIONS["train"] * len(people))
        val_end = train_end + round(FRACTIONS["val"] * len(people))
        for name, chunk in zip(FRACTIONS, np.split(people, [train_end, val_end])):
            split_of.update(dict.fromkeys(chunk, name))
    return patients["person"].map(split_of)


def list_recordings(patients: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """One row per wav. Label is 1 only where the murmur was actually heard."""
    info = patients.set_index("patient")
    rows = []
    for wav in sorted((data_dir / "training_data").glob("*.wav")):
        patient, location = wav.stem.split("_")[:2]  # repeats look like 12345_AV_2
        patient = int(patient)
        if patient not in info.index:
            continue
        p = info.loc[patient]
        heard_at = p["murmur_locations"].split("+")
        rows.append({
            "file": wav.name,
            "patient": patient,
            "person": p["person"],
            "location": location,
            "patient_label": int(p["murmur"] == "Present"),
            "label": int(p["murmur"] == "Present" and location in heard_at),
            "split": p["split"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("splits/recordings.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = find_data_dir(args.data)
    patients = load_patients(data_dir / "training_data.csv")
    print("All patients:", patients["murmur"].value_counts().to_dict())

    patients = patients[patients["murmur"] != "Unknown"].copy()
    patients["split"] = assign_splits(patients, args.seed)
    recordings = list_recordings(patients, data_dir)

    assert recordings.groupby("person")["split"].nunique().max() == 1, "a person is in two splits"

    by_split = recordings.groupby("split")
    summary = pd.DataFrame({
        "patients": by_split["patient"].nunique(),
        "patients_murmur": recordings[recordings["patient_label"] == 1].groupby("split")["patient"].nunique(),
        "recordings": by_split.size(),
        "recordings_murmur": by_split["label"].sum(),
    }).loc[list(FRACTIONS)]
    summary["murmur_%"] = (100 * summary["recordings_murmur"] / summary["recordings"]).round(1)
    print(summary.to_string())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    recordings.to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
