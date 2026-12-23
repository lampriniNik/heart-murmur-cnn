"""Turn heart sound recordings into log-mel spectrograms and serve them to PyTorch.

Usage:
    python src/dataset.py      # writes features/ and figures/dataset_examples.png
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, stft
from torch.utils.data import Dataset

RATE = 4000                # Hz, sampling rate of every CirCor recording
WINDOW = 200               # samples, 50 ms
HOP = 100                  # samples, 25 ms -> 40 frames per second
N_FFT = 1024
N_MELS = 64
F_MIN, F_MAX = 25.0, 800.0
CROP_SECONDS = 5.0
CROP_FRAMES = int(CROP_SECONDS * RATE / HOP)


def mel_filterbank() -> np.ndarray:
    """Triangular filters, narrow at low and wide at high frequencies. Shape (N_MELS, bins)."""
    to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = to_hz(np.linspace(to_mel(F_MIN), to_mel(F_MAX), N_MELS + 2))
    freqs = np.fft.rfftfreq(N_FFT, 1 / RATE)
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - left) / (centre - left)
    falling = (right - freqs) / (right - centre)
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


MEL = mel_filterbank()
BANDPASS = butter(4, [F_MIN, F_MAX], btype="bandpass", fs=RATE, output="sos")


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Return a (frames, N_MELS) array, normalised per recording."""
    audio = sosfiltfilt(BANDPASS, audio.astype(np.float64))
    _, _, spectrum = stft(audio, RATE, nperseg=WINDOW, noverlap=WINDOW - HOP, nfft=N_FFT)
    power = MEL @ (np.abs(spectrum) ** 2)
    decibels = 10 * np.log10(power + 1e-10 * power.max() + 1e-20)
    # Median and percentiles, so that a single loud click does not set the scale.
    low, middle, high = np.percentile(decibels, [5, 50, 95])
    scaled = 2 * (decibels - middle) / (high - low + 1e-6)
    return np.clip(scaled, -3, 3).T.astype(np.float16)


def build_features(recordings: pd.DataFrame, wav_dir: Path, out_dir: Path) -> None:
    """Store all spectrograms in one array, plus a table that says where each one starts."""
    chunks, offsets, lengths, position = [], [], [], 0
    for i, name in enumerate(recordings["file"], start=1):
        rate, audio = wavfile.read(wav_dir / name)
        if rate != RATE:
            raise SystemExit(f"{name} is sampled at {rate} Hz, expected {RATE}")
        features = log_mel(audio)
        chunks.append(features)
        offsets.append(position)
        lengths.append(len(features))
        position += len(features)
        if i % 500 == 0:
            print(f"  {i}/{len(recordings)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "logmel.npy", np.concatenate(chunks))
    recordings.assign(offset=offsets, frames=lengths).to_csv(out_dir / "index.csv", index=False)


class HeartSounds(Dataset):
    """5-second crops of one split.

    Training: one random crop per recording, different in every epoch.
    Validation and test: fixed overlapping crops that cover the whole recording.
    Each item is (spectrogram [1, N_MELS, CROP_FRAMES], label, row in self.table).
    """

    def __init__(self, split: str, features_dir: Path | str = "features"):
        features_dir = Path(features_dir)
        index = pd.read_csv(features_dir / "index.csv")
        self.table = index[index["split"] == split].reset_index(drop=True)
        self.features = np.load(features_dir / "logmel.npy", mmap_mode="r")
        self.random_crops = split == "train"
        if self.random_crops:
            self.crops = [(row, None) for row in range(len(self.table))]
        else:
            self.crops = [(row, start) for row, frames in enumerate(self.table["frames"])
                          for start in self._fixed_starts(frames)]

    @staticmethod
    def _fixed_starts(frames: int) -> list[int]:
        last = max(0, frames - CROP_FRAMES)
        return sorted({*range(0, last, CROP_FRAMES // 2), last})

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, i: int):
        row, start = self.crops[i]
        record = self.table.iloc[row]
        frames = int(record["frames"])
        if start is None:
            start = int(torch.randint(max(0, frames - CROP_FRAMES) + 1, (1,)))
        begin = int(record["offset"]) + start
        crop = np.array(self.features[begin : begin + min(CROP_FRAMES, frames)], dtype=np.float32)
        if len(crop) < CROP_FRAMES:  # recording shorter than a crop: repeat it
            crop = np.resize(crop, (CROP_FRAMES, N_MELS))
        return torch.from_numpy(crop.T.copy())[None], torch.tensor(float(record["label"])), row


def plot_examples(dataset: HeartSounds, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
    for column, label in enumerate([0, 1]):
        rows = dataset.table.index[dataset.table["label"] == label][:3]
        for ax, row in zip(axes[:, column], rows):
            image = dataset[row][0][0]
            ax.imshow(image, origin="lower", aspect="auto", cmap="magma", vmin=-2, vmax=2,
                      extent=(0, CROP_SECONDS, 0, N_MELS))
            ax.set_title(f"{dataset.table.loc[row, 'file']} - {'murmur' if label else 'no murmur'}")
    fig.supxlabel("Time (s)")
    fig.supylabel("Mel band")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--recordings", type=Path, default=Path("splits/recordings.csv"))
    parser.add_argument("--out", type=Path, default=Path("features"))
    args = parser.parse_args()

    matches = sorted(args.data.rglob("training_data.csv"))
    if not matches:
        raise SystemExit(f"training_data.csv not found under {args.data}/")
    recordings = pd.read_csv(args.recordings)
    print(f"Computing {len(recordings)} spectrograms")
    build_features(recordings, matches[0].parent / "training_data", args.out)

    for split in ("train", "val", "test"):
        dataset = HeartSounds(split, args.out)
        print(f"{split:5s} {len(dataset.table):5d} recordings, {len(dataset):5d} crops")
    train = HeartSounds("train", args.out)
    print("One item:", tuple(train[0][0].shape))
    plot_examples(train, Path("figures/dataset_examples.png"))
    print("Saved features/ and figures/dataset_examples.png")


if __name__ == "__main__":
    main()
