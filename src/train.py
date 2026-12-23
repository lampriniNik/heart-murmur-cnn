"""Train the murmur CNN and keep the epoch with the best validation AUPRC.

Usage:
    python src/train.py --quick     # 2 short epochs, only to check that everything runs
    python src/train.py             # full training
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import HeartSounds
from model import MurmurCNN


def mask_spectrogram(x: torch.Tensor, max_mel: int = 8, max_frames: int = 20) -> torch.Tensor:
    """SpecAugment: hide one random frequency band and one random time span per example."""
    x = x.clone()
    _, _, mels, frames = x.shape
    for example in x:
        height = int(torch.randint(max_mel + 1, (1,)))
        top = int(torch.randint(mels - height + 1, (1,)))
        example[:, top : top + height, :] = 0
        width = int(torch.randint(max_frames + 1, (1,)))
        left = int(torch.randint(frames - width + 1, (1,)))
        example[:, :, left : left + width] = 0
    return x


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, device, title) -> float:
    model.train()
    total, count = 0.0, 0
    bar = tqdm(loader, desc=title, unit="batch", leave=False, dynamic_ncols=True)
    for x, y, _ in bar:
        x, y = mask_spectrogram(x).to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(y)
        count += len(y)
        bar.set_postfix(loss=f"{total / count:.3f}")
    return total / count


@torch.no_grad()
def predict_recordings(model, loader, table: pd.DataFrame, device, title="validation") -> pd.DataFrame:
    """Score every crop, then average the crops of each recording."""
    model.eval()
    scores, rows = [], []
    for x, _, row in tqdm(loader, desc=title, unit="batch", leave=False, dynamic_ncols=True):
        scores.append(torch.sigmoid(model(x.to(device))).cpu())
        rows.append(row)
    crops = pd.DataFrame({"row": torch.cat(rows).numpy(), "score": torch.cat(scores).numpy()})
    mean = crops.groupby("row")["score"].mean()
    return table.loc[mean.index].assign(score=mean)


def compute_metrics(recordings: pd.DataFrame) -> dict[str, float]:
    # A patient is as suspicious as their most suspicious recording.
    patients = recordings.groupby("patient").agg(label=("patient_label", "first"), score=("score", "max"))
    return {
        "auprc": average_precision_score(recordings["label"], recordings["score"]),
        "auroc": roc_auc_score(recordings["label"], recordings["score"]),
        "patient_auprc": average_precision_score(patients["label"], patients["score"]),
        "patient_auroc": roc_auc_score(patients["label"], patients["score"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10, help="stop after this many epochs without improvement")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="2 epochs on 256 recordings")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.quick:
        args.epochs, args.out = 2, Path("runs/quick")
    args.out.mkdir(parents=True, exist_ok=True)

    train_set = HeartSounds("train", args.features)
    val_set = HeartSounds("val", args.features)
    positives = int(train_set.table["label"].sum())
    pos_weight = (len(train_set.table) - positives) / positives
    train_data = Subset(train_set, torch.randperm(len(train_set))[:256].tolist()) if args.quick else train_set

    train_loader = DataLoader(train_data, args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.workers, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, 128, num_workers=args.workers, persistent_workers=args.workers > 0)

    model = MurmurCNN().to(device)
    # Murmurs are rare, so missing one costs pos_weight times more.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.epochs * len(train_loader))

    print(f"Device: {device} | train: {len(train_data)} recordings | val: {len(val_set.table)} recordings")
    print(f"Murmurs in train: {positives} (pos_weight {pos_weight:.1f})")
    print(f"AUPRC of random guessing on val: {val_set.table['label'].mean():.3f}\n")
    print("epoch    loss   AUPRC   AUROC | patient AUPRC   AUROC |  time")

    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        began = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, device,
                               f"epoch {epoch}/{args.epochs}")
        metrics = compute_metrics(predict_recordings(model, val_loader, val_set.table, device))
        history.append({"epoch": epoch, "loss": loss, **metrics})
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)

        improved = metrics["auprc"] > best
        if improved:
            best, best_epoch = metrics["auprc"], epoch
            torch.save(model.state_dict(), args.out / "best.pt")
        print(f"{epoch:3d}/{args.epochs:<3d} {loss:6.3f}  {metrics['auprc']:6.3f}  {metrics['auroc']:6.3f} |"
              f"        {metrics['patient_auprc']:6.3f}  {metrics['patient_auroc']:6.3f} |"
              f" {time.time() - began:4.0f}s{'  * best' if improved else ''}")
        if epoch - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping.")
            break

    print(f"\nBest validation AUPRC {best:.3f} at epoch {best_epoch}, saved in {args.out}/best.pt")


if __name__ == "__main__":
    main()
