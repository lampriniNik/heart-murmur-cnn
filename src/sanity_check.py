"""Does the model still work once the murmur is removed?

Every validation recording is edited in several ways and scored again. Removed
sound is replaced with sound from the same recording, never with artificial silence.

  original              nothing changed
  systole removed       systole filled with diastole -> systolic murmur gone
  control: diastole     as many diastole frames filled with other diastole frames
  control: systole      systole frames filled with other systole frames, murmur stays

If the model listens to the murmur, "systole removed" should fall far below the
controls. If it stays high, the model relies on something else in the recording.

Usage:
    python src/sanity_check.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import CROP_FRAMES, HeartSounds
from evaluate import load_model
from explain import frame_phases

SYSTOLE, DIASTOLE = 2, 4
MIN_FRAMES = 80  # skip recordings with less than 2 s of annotated heartbeats


def annotated_stretch(phases: np.ndarray) -> slice:
    """Longest run of consecutive annotated frames."""
    padded = np.concatenate([[0], (phases > 0).astype(int), [0]])
    change = np.diff(padded)
    starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    if len(starts) == 0:
        return slice(0, 0)
    longest = np.argmax(ends - starts)
    return slice(starts[longest], ends[longest])


def fill(sound: np.ndarray, target: np.ndarray, source: np.ndarray, rng) -> np.ndarray:
    """Replace the target frames with randomly drawn source frames."""
    edited = sound.copy()
    edited[target] = sound[rng.choice(source, size=len(target))]
    return edited


def edit_versions(sound: np.ndarray, phases: np.ndarray, rng) -> dict[str, np.ndarray]:
    is_systole = phases == SYSTOLE
    # Annotated borders are not exact, so also take one frame (25 ms) on each side.
    wide = is_systole | np.roll(is_systole, 1) | np.roll(is_systole, -1)
    systole, diastole = np.flatnonzero(wide), np.flatnonzero((phases == DIASTOLE) & ~wide)
    some_diastole = rng.choice(diastole, size=min(len(systole), len(diastole)), replace=False)
    return {
        "original": sound,
        "systole removed": fill(sound, systole, diastole, rng),
        "control: diastole": fill(sound, some_diastole, diastole, rng),
        "control: systole": fill(sound, systole, np.flatnonzero(is_systole), rng),
    }


@torch.no_grad()
def score(model, sound: np.ndarray) -> float:
    """Mean logit over 5-second crops. Short sounds are repeated."""
    if len(sound) < CROP_FRAMES:
        sound = np.resize(sound, (CROP_FRAMES, sound.shape[1]))
    last = len(sound) - CROP_FRAMES
    starts = sorted({*range(0, last, CROP_FRAMES // 2), last})
    batch = np.stack([sound[s : s + CROP_FRAMES].T for s in starts])[:, None]
    return model(torch.from_numpy(batch)).mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--run", type=Path, default=Path("runs/baseline"))
    args = parser.parse_args()

    wav_dir = sorted(args.data.rglob("training_data.csv"))[0].parent / "training_data"
    dataset, model = HeartSounds("val", args.features), load_model(args.run)
    rng = np.random.default_rng(0)

    rows = []
    for record in dataset.table.itertuples():
        phases = frame_phases((wav_dir / record.file).with_suffix(".tsv"), record.frames)
        stretch = annotated_stretch(phases)
        phases = phases[stretch]
        if len(phases) < MIN_FRAMES or not {SYSTOLE, DIASTOLE} <= set(phases):
            continue
        sound = np.array(dataset.features[record.offset : record.offset + record.frames], dtype=np.float32)[stretch]
        versions = edit_versions(sound, phases, rng)
        rows.append({"label": record.label, **{name: score(model, s) for name, s in versions.items()}})
    results = pd.DataFrame(rows)

    label = results.pop("label")
    print(f"{len(results)} recordings, {label.sum()} with a murmur. Random guessing: AUPRC {label.mean():.3f}\n")
    print(f"{'version':20s} {'AUPRC':>6s} {'AUROC':>6s}   mean logit: murmur  no murmur")
    for name, scores in results.items():
        print(f"{name:20s} {average_precision_score(label, scores):6.3f} {roc_auc_score(label, scores):6.3f}"
              f" {scores[label == 1].mean():19.2f} {scores[label == 0].mean():10.2f}")


if __name__ == "__main__":
    main()
