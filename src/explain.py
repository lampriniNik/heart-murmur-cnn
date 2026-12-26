"""Does the model really listen to the murmur? Two checks against the heart phases.

1. Grad-CAM: where does the network look? 1.0 = as much as in an average moment.
2. Hiding: silence one phase in the spectrogram and see how much the score falls.
   This one is the stronger test, because it changes the input and watches the effect.

Usage:
    python src/explain.py      # validation, writes figures/gradcam.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import CROP_FRAMES, CROP_SECONDS, HOP, N_MELS, RATE, HeartSounds
from evaluate import load_model

PHASES = {1: "S1", 2: "systole", 3: "S2", 4: "diastole"}


def frame_phases(tsv: Path, frames: int) -> np.ndarray:
    """Heart phase (0 = unannotated) of every spectrogram frame."""
    segments = pd.read_csv(tsv, sep="\t", header=None, names=["start", "end", "phase"])
    times = np.arange(frames) * HOP / RATE
    phases = np.zeros(frames, dtype=int)
    for segment in segments.itertuples():
        phases[(times >= segment.start) & (times < segment.end)] = int(segment.phase)
    return phases


def grad_cam(model, x: torch.Tensor) -> np.ndarray:
    """Heatmap [N_MELS, CROP_FRAMES] from the third block, about 0.1 s per cell."""
    kept = {}
    layer = model.features[2][5]  # last ReLU before pooling
    hook = layer.register_forward_hook(lambda module, inputs, output: kept.update(maps=output))
    logit = model(x)
    hook.remove()
    gradient = torch.autograd.grad(logit.sum(), kept["maps"])[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * kept["maps"]).sum(dim=1, keepdim=True))
    return F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()


def analyse(model, dataset: HeartSounds, wav_dir: Path) -> pd.DataFrame:
    """One row per crop that is at least half annotated."""
    phases_of, rows = {}, []
    for i, (row, start) in enumerate(dataset.crops):
        record = dataset.table.loc[row]
        if record["frames"] < CROP_FRAMES:
            continue
        if row not in phases_of:
            phases_of[row] = frame_phases((wav_dir / record["file"]).with_suffix(".tsv"), record["frames"])
        phases = phases_of[row][start : start + CROP_FRAMES]
        if (phases > 0).mean() < 0.5 or not all((phases == p).any() for p in PHASES):
            continue

        x = dataset[i][0][None]
        cam = grad_cam(model, x).mean(axis=0)
        variants = [x]
        for phase in PHASES:
            hidden = x.clone()
            hidden[..., torch.from_numpy(phases == phase)] = 0  # 0 is the median level
            variants.append(hidden)
        with torch.no_grad():
            logits = model(torch.cat(variants)).numpy()

        result = {"crop": i, "row": row, "label": record["label"], "logit": logits[0]}
        for k, (phase, name) in enumerate(PHASES.items(), start=1):
            result[f"time_{name}"] = (phases == phase).mean()
            result[f"cam_{name}"] = cam[phases == phase].mean() / (cam[phases > 0].mean() + 1e-9)
            result[f"drop_{name}"] = logits[0] - logits[k]
        rows.append(result)
    return pd.DataFrame(rows)


def plot(model, dataset: HeartSounds, wav_dir: Path, examples: list, path: Path) -> None:
    fig, axes = plt.subplots(len(examples), 2, figsize=(14, 2.4 * len(examples)), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    extent = (0, CROP_SECONDS, 0, N_MELS)
    for (left, right), (title, crop) in zip(axes, examples):
        row, start = dataset.crops[crop]
        record = dataset.table.loc[row]
        phases = frame_phases((wav_dir / record["file"]).with_suffix(".tsv"), record["frames"])
        systole = phases[start : start + CROP_FRAMES] == 2
        x = dataset[crop][0][None]
        with torch.no_grad():
            score = torch.sigmoid(model(x)).item()
        for ax in (left, right):
            ax.imshow(x[0, 0], origin="lower", aspect="auto", extent=extent, vmin=-2, vmax=2,
                      cmap="magma" if ax is left else "gray")
            ax.fill_between(np.arange(CROP_FRAMES) * HOP / RATE, 0, 2.5, where=systole, step="post", color="cyan")
        cam = grad_cam(model, x)
        cam = cam / (cam.max() + 1e-9)
        right.imshow(cam, origin="lower", aspect="auto", extent=extent, cmap="inferno", vmin=0, vmax=1, alpha=0.6 * cam**0.5)
        left.set_title(f"{record['file']} - {title}")
        right.set_title(f"where the CNN looks (score {score:.2f})")
    fig.supxlabel("Time (s), cyan = systole")
    fig.supylabel("Mel band")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--run", type=Path, default=Path("runs/baseline"))
    args = parser.parse_args()

    wav_dir = sorted(args.data.rglob("training_data.csv"))[0].parent / "training_data"
    dataset, model = HeartSounds("val", args.features), load_model(args.run)
    crops = analyse(model, dataset, wav_dir)

    # Average the crops of a recording first, so long recordings do not count more.
    murmurs = crops[(crops["label"] == 1) & (crops["logit"] > 0)].groupby("row").mean()
    print(f"{len(murmurs)} recordings with a murmur that the model detects\n")
    print("phase      % of time   Grad-CAM   score drop when hidden (logit)")
    for name in PHASES.values():
        print(f"{name:9s} {100 * murmurs[f'time_{name}'].mean():9.0f}% {murmurs[f'cam_{name}'].mean():10.2f}"
              f" {murmurs[f'drop_{name}'].mean():12.2f}")
    print(f"\nHiding systole hurts more than hiding diastole in "
          f"{100 * (murmurs['drop_systole'] > murmurs['drop_diastole']).mean():.0f}% of them")

    best = crops.sort_values("logit", ascending=False).drop_duplicates("row")
    with_murmur, without = best[best["label"] == 1], best[best["label"] == 0]
    examples = [("murmur, found", c) for c in with_murmur["crop"].head(2)]
    examples += [("murmur, lowest score", c) for c in with_murmur["crop"].tail(1)]
    examples += [("no murmur, highest score", c) for c in without["crop"].head(1)]
    examples += [("no murmur, lowest score", c) for c in without["crop"].tail(1)]
    plot(model, dataset, wav_dir, examples, Path("figures/gradcam.png"))
    print("Saved figures/gradcam.png")


if __name__ == "__main__":
    main()
