"""Plot one CirCor heart sound recording: waveform, spectrogram and heart phases.

Usage:
    python src/plot_recording.py                     # first patient with a murmur
    python src/plot_recording.py --patient 13918 --location AV
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, works in plain WSL
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import spectrogram

LOCATIONS = ["AV", "PV", "TV", "MV"]  # aortic, pulmonary, tricuspid, mitral
SYSTOLE = 2  # segmentation labels: 0 unannotated, 1 S1, 2 systole, 3 S2, 4 diastole


def find_data_dir(root: Path) -> Path:
    """Return the folder that holds training_data.csv, wherever it was unzipped."""
    matches = sorted(root.rglob("training_data.csv"))
    if not matches:
        raise SystemExit(f"training_data.csv not found under {root}/ - is the dataset there?")
    return matches[0].parent


def choose_recording(table: pd.DataFrame, wav_dir: Path, patient: str | None, location: str | None):
    """Pick the requested recording, or the first available one with an audible murmur."""
    if patient is None:
        candidates = table[table["Murmur"] == "Present"]
    else:
        candidates = table[table["Patient ID"] == patient]
        if candidates.empty:
            raise SystemExit(f"Patient {patient} not found")

    for _, row in candidates.iterrows():
        if location:
            wanted = [location]
        elif isinstance(row["Murmur locations"], str):
            wanted = row["Murmur locations"].split("+")
        else:
            wanted = LOCATIONS
        for loc in wanted:
            path = wav_dir / f"{row['Patient ID']}_{loc}.wav"
            if path.exists():
                return path, row
    raise SystemExit("No matching recording found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--patient")
    parser.add_argument("--location", choices=LOCATIONS)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--out", type=Path, default=Path("figures/first_look.png"))
    args = parser.parse_args()

    data_dir = find_data_dir(args.data)
    wav_dir = data_dir / "training_data"
    table = pd.read_csv(data_dir / "training_data.csv", dtype=str)
    table = table.rename(columns={table.columns[0]: "Patient ID"})  # first column is the subject ID
    print(f"Patients: {len(table)} | recordings: {len(list(wav_dir.glob('*.wav')))}")
    print(table["Murmur"].value_counts().to_string())

    path, row = choose_recording(table, wav_dir, args.patient, args.location)
    rate, audio = wavfile.read(path)
    audio = audio.astype(np.float32)
    audio /= np.abs(audio).max() + 1e-9
    print(f"\n{path.name}: {len(audio) / rate:.1f} s at {rate} Hz, murmur: {row['Murmur']}")

    segments = pd.read_csv(path.with_suffix(".tsv"), sep="\t", header=None, names=["start", "end", "label"])

    # Start at the first annotated heartbeat: the edges of a recording are often noisy.
    annotated = segments[segments["label"] > 0]
    start = float(annotated["start"].min()) if len(annotated) else 0.0
    clip = audio[int(start * rate) : int((start + args.seconds) * rate)]
    end = start + len(clip) / rate

    # 50 ms windows with 80% overlap
    window = int(0.050 * rate)
    freqs, times, power = spectrogram(clip, rate, nperseg=window, noverlap=int(0.8 * window), nfft=1024)
    decibels = 10 * np.log10(power + 1e-12)

    fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    ax_wave.plot(start + np.arange(len(clip)) / rate, clip, linewidth=0.6, color="black")
    systoles = segments[(segments["label"] == SYSTOLE) & (segments["end"] > start) & (segments["start"] < end)]
    for i, seg in enumerate(systoles.itertuples()):
        ax_wave.axvspan(seg.start, seg.end, color="tab:orange", alpha=0.3, label="systole" if i == 0 else None)
    if len(systoles):
        ax_wave.legend(loc="upper right")
    ax_wave.set(title=f"{path.stem} - murmur: {row['Murmur']}", ylabel="Amplitude")

    ax_spec.pcolormesh(start + times, freqs, decibels, shading="auto", cmap="magma",
                       vmin=np.percentile(decibels, 20), vmax=decibels.max())
    ax_spec.set(ylim=(0, 800), xlim=(start, end), xlabel="Time (s)", ylabel="Frequency (Hz)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
