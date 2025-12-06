"""
Training script for the AttentionCalorieCNN model.

Features:
- Target (calorie) normalization
- OneCycleLR scheduler
- Automatic Mixed Precision (AMP)
- Early stopping on validation MAE
- Best checkpoint saving
- Training history CSV + loss/metric plots

Usage:
    python train.py --root /path/to/nutrition5k --metadata metadata.csv --epochs 60
"""

import os
import argparse
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from attention_model import AttentionCalorieCNN
from dataset import Nutrition5kDataset, create_dataloaders


@dataclass
class TrainConfig:
    # Paths
    root: str
    metadata: str = "metadata.csv"

    # Hyperparameters
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 2e-4
    dropout: float = 0.3

    # Training
    num_workers: int = 4
    use_amp: bool = True
    max_grad_norm: float = 2.0

    # Validation split
    val_ratio: float = 0.2
    use_metadata_split: bool = False  # use 'split' column if available

    # Early stopping
    patience: int = 10
    min_delta: float = 1.0  # minimum MAE improvement

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42):
    """Set random seeds for reproducible results."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AverageMeter:
    """Utility to track the average of some scalar quantity."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.value = 0.0
        self.sum = 0.0
        self.count = 0

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)

    def update(self, val: float, n: int = 1):
        self.value = val
        self.sum += val * n
        self.count += n


@torch.no_grad()
def compute_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    device: str,
):
    """Compute MAE, RMSE, R2 on a dataloader."""
    model.eval()

    preds = []
    targets = []

    for images, y in loader:
        images = images.to(device)
        y = y.to(device)

        y_pred, _ = model(images, return_attention=True)

        # denormalize predictions
        y_pred = y_pred * y_std + y_mean

        preds.append(y_pred.cpu())
        targets.append(y.cpu())

    preds = torch.cat(preds)
    targets = torch.cat(targets)

    mae = (preds - targets).abs().mean().item()
    rmse = torch.sqrt(((preds - targets) ** 2).mean()).item()

    ss_res = ((targets - preds) ** 2).sum()
    ss_tot = ((targets - targets.mean()) ** 2).sum()
    r2 = (1.0 - ss_res / ss_tot).item()

    return {"mae": mae, "rmse": rmse, "r2": r2}


@torch.no_grad()
def compute_target_stats(loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute mean and std of targets for normalization."""
    all_targets = []
    for _, y in loader:
        all_targets.append(y)

    targets = torch.cat(all_targets)
    mean = targets.mean()
    std = targets.std()

    print(f"[Target stats] mean: {mean:.1f} kcal, std: {std:.1f} kcal")
    return mean, std


def load_metadata(cfg: TrainConfig) -> pd.DataFrame:
    """Load metadata CSV and normalize column names."""
    csv_path = os.path.join(cfg.root, cfg.metadata)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata not found: {csv_path}")

    print(f"[Metadata] Loading from: {csv_path}")

    # Try common encodings
    df = None
    for encoding in ["utf-8", "latin-1", "iso-8859-1", "cp1252"]:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            print(f"[Metadata] Encoding used: {encoding}")
            break
        except UnicodeDecodeError:
            df = None
    if df is None:
        raise RuntimeError(f"Could not read {csv_path} with common encodings.")

    df.columns = [c.strip().lower() for c in df.columns]

    print(f"[Metadata] Columns: {list(df.columns)}")
    print(f"[Metadata] Rows: {len(df)}")

    return df


def create_train_val_split(
    df: pd.DataFrame, cfg: TrainConfig
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create the train/validation split.

    Two modes:
        1) If use_metadata_split=True and 'split' column exists, use it
        2) Otherwise use a random split with val_ratio
    """
    if cfg.use_metadata_split and "split" in df.columns:
        print("[Split] Using 'split' column from metadata")

        split_col = df["split"].astype(str).str.lower()
        train_df = df[split_col == "train"].copy()
        val_df = df[split_col.isin(["val", "dev", "valid", "validation"])].copy()

        if len(val_df) == 0:
            val_df = df[split_col == "test"].copy()
            print("[Split] Using 'test' as validation")
    else:
        print(f"[Split] Random split with val_ratio={cfg.val_ratio}")
        np.random.seed(42)

        indices = np.arange(len(df))
        np.random.shuffle(indices)

        n_val = int(len(df) * cfg.val_ratio)
        val_indices = set(indices[:n_val])

        train_mask = [i not in val_indices for i in range(len(df))]
        val_mask = [not m for m in train_mask]

        train_df = df[train_mask].copy()
        val_df = df[val_mask].copy()

    print(f"[Split] Train: {len(train_df)} samples")
    print(f"[Split] Val:   {len(val_df)} samples")
    return train_df, val_df


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    y_mean,
    y_std,
    device: str,
    epoch: int,
):
    """Train the model for a single epoch."""
    model.train()
    loss_meter = AverageMeter()

    for batch_idx, (images, y) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Normalize targets
        y_norm = (y - y_mean) / y_std

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            preds = model(images, return_attention=False)
            if not isinstance(preds, torch.Tensor):
                preds = preds[0]  # fallback if model returns (pred, attn)
            loss = F.mse_loss(preds, y_norm)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        loss_meter.update(loss.item(), images.size(0))

        if (batch_idx + 1) % 50 == 0:
            print(
                f"  Batch [{batch_idx + 1}/{len(loader)}] "
                f"| train loss: {loss_meter.avg:.4f}"
            )

    return loss_meter.avg


def train(cfg: TrainConfig):
    """Main training loop."""

    set_seed(42)

    print(f"[Device] {cfg.device}")
    if cfg.device == "cuda":
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")

    # DATA 
 

    df = load_metadata(cfg)
    train_df, val_df = create_train_val_split(df, cfg)

    train_loader, val_loader = create_dataloaders(
        train_df,
        val_df,
        root=cfg.root,
        batch_size=cfg.batch_size,
        img_size=cfg.img_size,
        num_workers=cfg.num_workers,
    )

    y_mean, y_std = compute_target_stats(train_loader)
    y_mean = y_mean.to(cfg.device)
    y_std = y_std.to(cfg.device)

    #MODEL 

    model = AttentionCalorieCNN(pretrained=True, dropout=cfg.dropout).to(cfg.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)


    #OPTIMIZER 

    optimizer = optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.lr,
        epochs=cfg.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=1e3,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)


    #TRAINING LOOP 

    history = {"train_loss": [], "val_mae": [], "val_rmse": [], "val_r2": []}

    best_mae = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, cfg.epochs + 1):
        print("
" + "=" * 80)
        print(f"EPOCH {epoch}/{cfg.epochs}")
        print("=" * 80)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            y_mean,
            y_std,
            cfg.device,
            epoch,
        )

        val_metrics = compute_metrics(model, val_loader, y_mean, y_std, cfg.device)

        print(f"
[Epoch {epoch}]")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val MAE:    {val_metrics['mae']:.2f} kcal")
        print(f"  Val RMSE:   {val_metrics['rmse']:.2f} kcal")
        print(f"  Val R²:     {val_metrics['r2']:.3f}")

        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_metrics["mae"])
        history["val_rmse"].append(val_metrics["rmse"])
        history["val_r2"].append(val_metrics["r2"])

        if val_metrics["mae"] < best_mae - cfg.min_delta:
            print(
                f"  Improved MAE: {best_mae:.2f} → {val_metrics['mae']:.2f} (saving model)"
            )
            best_mae = val_metrics["mae"]
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "y_mean": y_mean.item(),
                "y_std": y_std.item(),
                "best_mae": best_mae,
                "config": cfg.__dict__,
            }
            torch.save(checkpoint, "best_model.pt")
        else:
            epochs_without_improvement += 1
            print(f"  No improvement for {epochs_without_improvement} epoch(s)")
            if epochs_without_improvement >= cfg.patience:
                print("  Early stopping triggered.")
                break

    # SAVE RESULTS


    history_df = pd.DataFrame(history)
    history_df.to_csv("training_history.csv", index=False)
    print("Saved training_history.csv")

    # Loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(history["train_loss"], label="Train loss (normalized MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=200)
    print("Saved loss_curve.png")

    # Validation metrics
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["val_mae"])
    axes[0].set_title("Validation MAE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MAE (kcal)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["val_rmse"])
    axes[1].set_title("Validation RMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (kcal)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(history["val_r2"])
    axes[2].set_title("Validation R²")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("R²")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("val_metrics.png", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train AttentionCalorieCNN for calorie estimation"
    )

    parser.add_argument("--root", type=str, required=True, help="Path to dataset root")
    parser.add_argument(
        "--metadata", type=str, default="metadata.csv", help="Metadata CSV filename"
    )

    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--use-metadata-split", action="store_true")
    parser.add_argument("--patience", type=int, default=10)

    args = parser.parse_args()

    cfg = TrainConfig(
        root=args.root,
        metadata=args.metadata,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        val_ratio=args.val_ratio,
        use_metadata_split=args.use_metadata_split,
        patience=args.patience,
    )

    train(cfg)