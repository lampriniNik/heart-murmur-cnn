"""Prepare the recordings of the demo page (docs/) with the final ensemble.

Picks 8 test patients, mistakes included, and computes for each one a 10-second
clip, its spectrogram and an evidence map: every small patch of sound is replaced
with the quiet level of its frequency band, and the map shows how much the score falls.

Usage:
    python src/export_demo.py      # needs the predictions of ensemble.py --split test
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly, sosfiltfilt
from tqdm import tqdm

from dataset import BANDPASS, HOP, N_MELS, RATE, HeartSounds
from ensemble import RUNS
from evaluate import compute, load_model, to_patients
from explain import frame_phases

CLIP_FRAMES = 400                    # 10 s
PATCH_FRAMES, PATCH_STEP = 8, 4      # 0.2 s wide, every 0.1 s
PATCH_MELS = 8
AUDIO_RATE = 16000                   # browsers handle this better than 4000 Hz


def pick_patients(patients: pd.DataFrame, threshold: float, usable: set) -> list[int]:
    """3 murmurs found, 1 missed, 1 false alarm, 3 correct negatives, spread over the score range."""
    patients = patients[patients.index.isin(usable)].sort_values("score")
    alarm = patients["score"] >= threshold
    murmur = patients["label"] == 1

    def spread(group: pd.DataFrame, count: int) -> list[int]:
        if group.empty:
            return []
        places = np.linspace(0, len(group) - 1, count + 2)[1:-1].round().astype(int)
        return list(dict.fromkeys(group.index[places]))

    chosen = (spread(patients[murmur & alarm], 3) + spread(patients[murmur & ~alarm], 1)
              + spread(patients[~murmur & alarm], 1) + spread(patients[~murmur & ~alarm], 3))
    return [int(p) for p in np.random.default_rng(7).permutation(chosen)]  # the order must not give the answer away


@torch.no_grad()
def logits(models: list, batch: np.ndarray) -> np.ndarray:
    """Mean logit of the ensemble. batch: [n, frames, N_MELS]"""
    x = torch.from_numpy(batch.transpose(0, 2, 1).copy())[:, None]
    return np.mean([model(x).numpy() for model in models], axis=0)


def pick_clip(models: list, sound: np.ndarray, phases: np.ndarray) -> int:
    """Start of the clip that is most typical of the whole recording, among well annotated ones."""
    last = len(sound) - CLIP_FRAMES
    starts = np.array(sorted({*range(0, last, 40), last}))
    coverage = np.array([(phases[s : s + CLIP_FRAMES] > 0).mean() for s in starts])
    starts = starts[coverage >= 0.8 * coverage.max()]
    values = logits(models, np.stack([sound[s : s + CLIP_FRAMES] for s in starts]))
    return int(starts[np.argmin(np.abs(values - np.median(values)))])


def evidence_map(models: list, clip: np.ndarray, title: str) -> np.ndarray:
    """[CLIP_FRAMES, N_MELS]: fall of the logit when the sound around each point is hidden."""
    quiet = np.percentile(clip, 20, axis=0)
    total, count = np.zeros_like(clip), np.zeros_like(clip)
    patches = [(t, m) for t in range(0, CLIP_FRAMES - PATCH_FRAMES + 1, PATCH_STEP)
               for m in range(0, N_MELS, PATCH_MELS)]
    base = logits(models, clip[None])[0]
    for i in tqdm(range(0, len(patches), 64), desc=title, unit="batch", leave=False, dynamic_ncols=True):
        group = patches[i : i + 64]
        batch = np.repeat(clip[None], len(group), axis=0)
        for k, (t, m) in enumerate(group):
            hidden = batch[k, t : t + PATCH_FRAMES, m : m + PATCH_MELS]
            hidden[:] = np.minimum(hidden, quiet[m : m + PATCH_MELS])
        for (t, m), value in zip(group, base - logits(models, batch)):
            total[t : t + PATCH_FRAMES, m : m + PATCH_MELS] += value
            count[t : t + PATCH_FRAMES, m : m + PATCH_MELS] += 1
    return total / count


def write_audio(source: Path, start: int, target: Path) -> list[float]:
    """Save the filtered clip and return its outline (min and max per frame) for drawing."""
    _, audio = wavfile.read(source)
    audio = sosfiltfilt(BANDPASS, audio.astype(np.float64))
    clip = audio[start * HOP : (start + CLIP_FRAMES) * HOP]
    clip = np.clip(0.8 * clip / (np.percentile(np.abs(clip), 99.8) + 1e-9), -1, 1)
    fade = np.minimum(1, np.minimum(np.arange(len(clip)), np.arange(len(clip))[::-1]) / 80)
    loud = np.clip(resample_poly(clip * fade, AUDIO_RATE // RATE, 1), -1, 1)
    wavfile.write(target, AUDIO_RATE, (loud * 32000).astype(np.int16))
    pieces = clip[: len(clip) // 40 * 40].reshape(-1, 40)
    return np.stack([pieces.min(1), pieces.max(1)], axis=1).round(2).ravel().tolist()


def encode(image: np.ndarray, low: float, high: float) -> str:
    scaled = np.clip((image - low) / (high - low + 1e-9), 0, 1) * 255
    return base64.b64encode(scaled.round().astype(np.uint8).T.tobytes()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--names", nargs="+", default=RUNS)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()

    predictions = pd.read_csv(args.runs / "ensemble" / "predictions_test.csv")
    threshold = json.loads((args.runs / "ensemble" / "thresholds.json").read_text())["ensemble"]
    patients = to_patients(predictions)
    csv_path = sorted(args.data.rglob("training_data.csv"))[0]
    age = pd.read_csv(csv_path).set_index("Patient ID")["Age"].fillna("Unknown")
    wav_dir = csv_path.parent / "training_data"
    models = [load_model(args.runs / name) for name in args.names]
    features = HeartSounds("test", args.features).features

    # The recording that decides for a patient is the one with the highest score.
    deciding = predictions.sort_values("score", ascending=False).drop_duplicates("patient").set_index("patient")
    usable = deciding[(deciding["frames"] >= CLIP_FRAMES) & (deciding["label"] == deciding["patient_label"])]
    chosen = pick_patients(patients, threshold, set(usable.index))

    audio_dir = args.out / "recordings"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("*.wav"):
        old.unlink()

    clips, maps, items = [], [], []
    for number, patient in enumerate(chosen, start=1):
        record = deciding.loc[patient]
        sound = np.array(features[record["offset"] : record["offset"] + record["frames"]], dtype=np.float32)
        phases = frame_phases((wav_dir / record["file"]).with_suffix(".tsv"), len(sound))
        start = pick_clip(models, sound, phases)
        clips.append(sound[start : start + CLIP_FRAMES])
        maps.append(evidence_map(models, clips[-1], f"recording {number}/{len(chosen)}"))
        outline = write_audio(wav_dir / record["file"], start, audio_dir / f"{number}.wav")
        items.append({
            "audio": f"recordings/{number}.wav", "source": record["file"], "age": str(age[patient]),
            "location": record["location"], "murmur": bool(record["patient_label"]),
            "score": round(float(record["score"]), 3), "wave": outline,
            "phases": "".join(map(str, phases[start : start + CLIP_FRAMES])),
        })
        verdict = "alarm" if record["score"] >= threshold else "clear"
        print(f"{number}. {record['file']:14s} murmur: {str(items[-1]['murmur']):5s} "
              f"score {record['score']:.2f} -> {verdict}")

    # One scale for all maps, so an empty map really means that nothing raised the score.
    strongest = np.percentile(np.concatenate(maps), 99.5)
    for item, clip, evidence in zip(items, clips, maps):
        item["spectrogram"] = encode(clip, -1.5, 2.5)
        item["evidence"] = encode(evidence, 0.1 * strongest, strongest)

    metrics = compute(patients, threshold)
    alarm, murmur = patients["score"] >= threshold, patients["label"] == 1
    demo = {
        "seconds": CLIP_FRAMES * HOP / RATE, "frames": CLIP_FRAMES, "mels": N_MELS, "threshold": threshold,
        "test": {"patients": len(patients), "murmurs": int(murmur.sum()), "found": int((murmur & alarm).sum()),
                 "falseAlarms": int((~murmur & alarm).sum()), "auroc": round(float(metrics["AUROC"]), 2)},
        "recordings": items,
    }
    (args.out / "demo.js").write_text("window.DEMO = " + json.dumps(demo) + ";\n")
    print(f"Saved {args.out}/demo.js and {len(items)} clips")


if __name__ == "__main__":
    main()
