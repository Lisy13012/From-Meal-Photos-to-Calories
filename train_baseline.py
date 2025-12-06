"""
OralNet: Multi layer perceptron + sigmoid + MSE 

Input: flattened RGB images
Activation: Sigmoid
Loss: MSE 
Robust training: normalization, gradient clipping, early stopping
Plots: train/dev loss (epoch), dev metrics, pred-vs-true scatter, residual histogram
"""
#Load libraries
from __future__ import annotations
import os
import glob
from dataclasses import dataclass
from typing import Tuple, List, Optional
import csv
from collections import deque

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision
from torchvision import transforms

import matplotlib.pyplot as plt

# Tools
def set_seed(seed: int = 1337):
    """Fix random seeds"""
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class AverageMeter:
    """Track running average of a metric"""
    def __init__(self): self.reset()
    def reset(self): self.sum = 0.0; self.count = 0
    def update(self, v, n=1): self.sum += float(v) * n; self.count += n
    @property
    def avg(self): return self.sum / max(1, self.count)

@torch.no_grad()
def r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Compute R2 coefficient: 1 - (MSE / variance)"""
    mse = ((y_true - y_pred) ** 2).mean()
    var = y_true.var(unbiased=False).clamp_min(1e-8)
    return (1.0 - mse / var).item()

# Dataset (images → flatten) 
#Prefilter missing images (indeed, 1500 images were missing in the dataset, so we had to filter them)

class N5KImageOnlyFlat(Dataset):
    """
    Nutrition5k dataset: load RGB images + calories
    Flattens images to 1D vector for MLP input
    """
    def __init__(self, df: pd.DataFrame, root: str, size: int = 96, rotate_aug: bool = False):
        self.root = root
        self.size = size

        # Image transforms: resize
        tfm = [transforms.ToPILImage(), transforms.Resize((size, size))]
        '''if rotate_aug:
            tfm += [transforms.RandomChoice([
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270)),
            ])]'''
        #Was not working, will implement it later 
        tfm += [transforms.ToTensor()]
        self.tf = transforms.Compose(tfm)

        # Normalize column names & clean data
        df = df.reset_index(drop=True)
        if "plate_id" in df.columns:    id_series = df["plate_id"].astype(str)
        elif "dish_id" in df.columns:   id_series = df["dish_id"].astype(str)
        elif "id" in df.columns:        id_series = df["id"].astype(str)
        else:
            raise ValueError("No id column found (plate_id / dish_id / id).")
        cal = pd.to_numeric(df["calories"], errors="coerce")
        mask_valid = cal.notna() & id_series.notna()
        df = df[mask_valid]

        def candidate_globs(did: str):
            """Generate possible image paths for given dish ID"""
            # Handle IDs with/without "dish_" prefix
            did_noprefix = did.replace("dish_", "")
            ids = [did]
            if not did.startswith("dish_"):
                ids.append(f"dish_{did}")
            if did_noprefix != did:
                ids.append(did_noprefix)

            patterns = []
            for _id in ids:
                # Nutrition5k paths
                patterns.append(os.path.join(self.root, "imagery", "realsense_overhead", _id, "rgb.*"))
                patterns.append(os.path.join(self.root, "imagery", "phone_overhead", _id, "rgb.*"))
                patterns.append(os.path.join(self.root, "overhead_rgb", f"{_id}.*"))
            return patterns

        # Build items list: (image_path, calories)
        self.items = []
        missing = 0
        for _, r in df.iterrows():
            did = str(r.get("plate_id", r.get("dish_id", r.get("id"))))
            kcal = float(r["calories"])
            found_path = None
            for patt in candidate_globs(did):
                hits = glob.glob(patt)
                if hits:
                    found_path = hits[0]
                    break
            if found_path is not None:
                self.items.append((found_path, kcal))
            else:
                missing += 1

        kept = len(self.items)
        total = int(mask_valid.sum())
        print(f"[Dataset] Kept {kept}/{total} entries with images. Ignored missing images: {missing}")
        if kept == 0:
            raise RuntimeError("No image found for provided dish IDs. Check paths/IDs.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        """Load image and flatten to 1D vector"""
        path, kcal = self.items[idx]
        img = torchvision.io.read_image(path)  # CxHxW uint8
        x = self.tf(img).flatten()             # (3*S*S,)
        y = torch.tensor([kcal], dtype=torch.float32)
        return x, y

# Model : MLP with sigmoid
class Sigmoid(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)

class MLPRegressor(nn.Module):
    """
    Uses BatchNorm, Dropout for regularization
    """
    def __init__(self, in_dim: int, hid1: int = 1536, hid2: int = 384, p_drop: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(p_drop),
            nn.Linear(in_dim, hid1), Sigmoid(),
            nn.BatchNorm1d(hid1), nn.Dropout(p_drop),
            nn.Linear(hid1, hid2), Sigmoid(),
            nn.BatchNorm1d(hid2), nn.Dropout(p_drop),
            nn.Linear(hid2, 1),  # linear output for regression
        )
    def forward(self, x):
        return self.net(x).squeeze(1)

# Training 

@dataclass
class TrainConfig:
    """Centralized training hyperparameters"""
    root: str
    metadata: str = 'metadata.csv'
    img_size: int = 96
    batch_size: int = 128
    epochs: int = 60
    lr: float = 2e-3
    weight_decay: float = 2e-4  # L2 regularization
    num_workers: int = 4
    amp: bool = True  # Automatic Mixed Precision
    max_grad_norm: float = 2.0  # Gradient clipping
    val_ratio: float = 0.2
    use_metadata_split: bool = False  # Use 'split' column if available
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    iter_ma_window: int = 50  # Moving average window
    # Headerless CSV column indices (0-based)
    id_col_idx: Optional[int] = 0
    cal_col_idx: Optional[int] = 2
    # Robust CSV reading
    sep: Optional[str] = None  # Separator (None = auto-detect)
    force_no_header: bool = False

def _read_metadata(cfg: TrainConfig) -> pd.DataFrame:
    """
    Robust CSV parsing: handles header/headerless, multiple separators
    Returns normalized DataFrame with 'plate_id' and 'calories' columns
    """
    csv_path = cfg.metadata if os.path.isabs(cfg.metadata) else os.path.join(cfg.root, cfg.metadata)
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    def _read_with_sep(sep, header):
        return pd.read_csv(
            csv_path,
            sep=sep,
            engine="python",
            header=(None if header is False else 'infer'),
            quoting=csv.QUOTE_MINIMAL,
            on_bad_lines="skip"
        )

    df = None
    has_header = not cfg.force_no_header

#We made 2 case scenarios to load the CSV with the data to avoid some issues during loading the CSV
    # 1) User-specified separator
    if cfg.sep:
        try:
            df = _read_with_sep(cfg.sep, header=(not cfg.force_no_header))
            has_header = not cfg.force_no_header
        except Exception as e:
            raise RuntimeError(f"Failed to read CSV with sep='{cfg.sep}': {e}")

    # 2) Auto-detect: try with header, then headerless with common separators
    if df is None:
        if not cfg.force_no_header:
            try:
                df = pd.read_csv(csv_path, sep=None, engine="python",
                                 quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip")
                has_header = True
                hdr_sample = [str(c).lower() for c in df.columns[:3]]
                # Check if headers look like data values
                if any(c.startswith('dish_') or c.replace('.', '', 1).isdigit() for c in hdr_sample):
                    df = None
                    has_header = False
            except Exception:
                df = None
                has_header = False
# French version of excel uses "," instead of "." to write numbers (and we have the French excel versions)...
        if df is None:
            # Try common separators without header
            for sep_try in ["\t", ",", ";", "|", r"\s+"]:
                try:
                    df = _read_with_sep(sep_try, header=False)
                    has_header = False
                    break
                except Exception:
                    df = None
            if df is None:
                raise RuntimeError("Failed to parse metadata file with multiple strategies.")

    # Process with headers
    if has_header:
        df.columns = [str(c).strip().lower() for c in df.columns]
        id_cols  = ['dish_id', 'plate_id', 'id']
        cal_cols = ['total_calories', 'calories', 'calorie', 'calories_kcal',
                    'energy_kcal', 'total_energy_kcal', 'kcal', 'total_cal']
        id_col  = next((c for c in id_cols if c in df.columns), None)
        cal_col = next((c for c in cal_cols if c in df.columns), None)
        if id_col is None or cal_col is None:
            raise ValueError(f"Header detected but missing required columns. Found: {list(df.columns)[:15]}")
        out = df[[id_col, cal_col]].copy()
        out.rename(columns={id_col: 'plate_id', cal_col: 'calories'}, inplace=True)
        if 'split' in df.columns:
            out['split'] = df['split'].astype(str)
    else:
        # Process headerless: use column indices
        ncols = df.shape[1]

        # Fix for single-column read: manually split
        if ncols == 1:
            s0 = df.iloc[:, 0].astype(str)
            tmp = s0.str.split(",", expand=True)
            if tmp.shape[1] < 2:
                tmp = s0.str.split(r"[,;|\s]+", expand=True)
            df = tmp
            ncols = df.shape[1]

        id_idx  = 0 if cfg.id_col_idx  is None else int(cfg.id_col_idx)
        cal_idx = 2 if cfg.cal_col_idx is None else int(cfg.cal_col_idx)

        # Auto-fix for 2-column CSV
        if ncols == 2 and cal_idx >= 2:
            cal_idx = 1

        if id_idx >= ncols or cal_idx >= ncols:
            sample = df.head(3).to_string(index=False)
            raise ValueError(
                f"Headerless CSV has {ncols} column(s). "
                f"id_col_idx={id_idx}, cal_col_idx={cal_idx} invalid.\n"
                f"Sample read:\n{sample}\n"
                f"Try: --force-no-header --sep ',' --id-col-idx 0 --cal-col-idx 1"
            )

        out = df.iloc[:, [id_idx, cal_idx]].copy()
        out.columns = ['plate_id', 'calories']

    # Cleaning
    out = out.dropna(subset=['plate_id', 'calories'])
    out['plate_id'] = out['plate_id'].astype(str).str.strip()
    out['calories'] = pd.to_numeric(out['calories'], errors='coerce')
    out = out.dropna(subset=['calories'])

    if len(out) == 0:
        raise ValueError("After parsing/cleaning, metadata is empty. Check your indices or file content.")

    print(f"[Meta] rows={len(out)} | unique dishes={out['plate_id'].nunique()}")
    return out

#This way to split the data between the train and the test sets is a bit broken.
#Indeed, there could be a dish which is only in the test set and NOT in the train set
#Next time, we have to make sure the algo is been "tested" on something it has learned 
def make_loaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader, int]:
    """
    Create train/val DataLoaders
    Split strategy: use metadata 'split' column OR random split by val_ratio
    """
    df = _read_metadata(cfg)

    if cfg.use_metadata_split and 'split' in df.columns:
        # Use provided split column
        split_col = df['split'].astype(str).str.lower()
        train_df = df[split_col.eq('train')]
        val_df   = df[split_col.isin(['val','dev','valid','validation'])]
        if len(val_df) == 0 and split_col.eq('test').any():
            val_df = df[split_col.eq('test')]
        split_info = 'metadata split'
    else:
        # Random split
        rng = np.random.default_rng(1337)
        idx = np.arange(len(df)); rng.shuffle(idx)
        n_val = int(len(df) * cfg.val_ratio)
        val_idx = set(idx[:n_val])
        mask_val = [i in val_idx for i in range(len(df))]
        mask_tr  = [not m for m in mask_val]
        train_df = df[mask_tr]
        val_df   = df[mask_val]
        split_info = f'val_ratio={cfg.val_ratio}'

    in_dim = 3 * cfg.img_size * cfg.img_size
    train_ds = N5KImageOnlyFlat(train_df, cfg.root, cfg.img_size, rotate_aug=True)
    val_ds   = N5KImageOnlyFlat(val_df,   cfg.root, cfg.img_size, rotate_aug=False)

    train_ld = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, pin_memory=True)
    val_ld   = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                          num_workers=cfg.num_workers, pin_memory=True)

    print(f"Loaded {len(train_df)} train / {len(val_df)} dev samples ({split_info})")
    return train_ld, val_ld, in_dim

def compute_target_stats(loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute mean and std of target values (calories) for normalization"""
    ys = []
    for _, y in loader: ys.append(y)
    y = torch.cat(ys, dim=0).squeeze(1)
    mean = y.mean(); std = y.std().clamp_min(1e-6)
    return mean, std

@torch.no_grad()
def val_norm_mse(model: nn.Module, loader: DataLoader, y_mean, y_std, device) -> float:
    """Compute normalized MSE on validation set"""
    model.eval()
    tot = 0.0; n = 0
    for x, y in loader:
        x = x.to(device); y = y.to(device).squeeze(1)
        y_n = (y - y_mean.to(device)) / y_std.to(device)
        p_n = model(x)
        loss = F.mse_loss(p_n, y_n, reduction='sum')
        tot += loss.item(); n += y.size(0)
    return tot / max(1, n)

@torch.no_grad()
def scatter_pred_vs_true(model, loader, y_mean, y_std, device, out='scatter_dev.png'):
    """Generate scatter plot: predictions vs ground truth"""
    model.eval(); yt=[]; yp=[]
    for x, y in loader:
        x=x.to(device); y=y.to(device).squeeze(1)
        p = model(x) * y_std.to(device) + y_mean.to(device)  # Denormalize
        yt.append(y.cpu()); yp.append(p.cpu())
    yt=torch.cat(yt).numpy(); yp=torch.cat(yp).numpy()
    plt.figure()
    plt.scatter(yt, yp, s=8, alpha=0.5)
    lim = [float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))]
    plt.plot(lim, lim, '--')  # y=x line (perfect prediction)
    plt.xlabel('True (kcal)'); plt.ylabel('Pred (kcal)')
    plt.title('Prediction vs Truth (Dev)')
    plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(out, dpi=200)
    print(f"Saved: {out}")

@torch.no_grad()
def residual_hist(model, loader, y_mean, y_std, device, out='residual_hist.png'):
    """Generate histogram of residuals (True - Pred)"""
    model.eval(); res=[]
    for x, y in loader:
        x=x.to(device); y=y.to(device).squeeze(1)
        p = model(x) * y_std.to(device) + y_mean.to(device)
        res.append((y - p).cpu())
    res=torch.cat(res).numpy()
    plt.figure()
    plt.hist(res, bins=40, alpha=0.85)
    plt.xlabel('Residual (True - Pred) [kcal]'); plt.ylabel('Count')
    plt.title('Residual Histogram (Dev)')
    plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(out, dpi=200)
    print(f"Saved: {out}")

def bin_index(values: torch.Tensor, width: int) -> torch.Tensor:
    """Convert continuous values to bin indices"""
    return torch.floor(values / float(width)).long()

def evaluate_reg(model, loader, y_mean, y_std, device, bin_width: int = 50):
    """
    Evaluate model with multiple metrics:
    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    - R**2: Coefficient of determination
    """
    model.eval(); yt=[]; yp=[]
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device); y = y.to(device).squeeze(1)
            p_n = model(x)
            p = p_n * y_std.to(device) + y_mean.to(device)
            yt.append(y.cpu()); yp.append(p.cpu())
    yt = torch.cat(yt); yp = torch.cat(yp)

    mae  = (yt - yp).abs().mean().item()
    rmse = torch.sqrt(((yt - yp) ** 2).mean()).item()
    r2   = r2_score(yt, yp)

    return mae, rmse, r2

def moving_average(arr: List[float], k: int) -> np.ndarray:
    """Compute moving average over window k for smoothing curves"""
    if k <= 1 or len(arr) == 0: return np.asarray(arr, dtype=float)
    q = deque(maxlen=k); out=[]; s=0.0
    for v in arr:
        if len(q) == k: s -= q[0]
        q.append(v); s += v
        out.append(s / len(q))
    return np.asarray(out, dtype=float)

# Train loop
def train(cfg: TrainConfig):
    """
    Main training loop:
    - Train with batch processing
    - Validate each epoch
    - Early stopping on MAE
    - Generate plots
    """
    set_seed()
    train_ld, val_ld, in_dim = make_loaders(cfg)
    y_mean, y_std = compute_target_stats(train_ld)

    model = MLPRegressor(in_dim).to(cfg.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(train_ld))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.1, div_factor=10.0, final_div_factor=1e3
    )

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and cfg.device.startswith('cuda'))

    best_mae = float('inf'); patience = 10; bad = 0

    # History tracking
    train_mse_hist, val_mse_hist, val_mae_hist, val_rmse_hist, val_r2_hist = [], [], [], [], []

    train_iter_loss: List[float] = []  # Per-iteration loss
    iter_x: List[int] = []
    dev_points_iter: List[int] = []  # Dev checkpoints
    dev_points_loss: List[float] = []
    global_iter = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train(); meter = AverageMeter()
        for x, y in train_ld:
            x = x.to(cfg.device); y = y.to(cfg.device).squeeze(1)
            y_n = (y - y_mean.to(cfg.device)) / y_std.to(cfg.device)  # Normalize targets
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                pred_n = model(x)
                loss = F.mse_loss(pred_n, y_n)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer); scaler.update()
            scheduler.step()

            lval = loss.item()
            train_iter_loss.append(lval)
            global_iter += 1; iter_x.append(global_iter)
            meter.update(lval, y.size(0))

        # Validation
        mae, rmse, r2 = evaluate_reg(model, val_ld, y_mean, y_std, cfg.device)
        val_mse = val_norm_mse(model, val_ld, y_mean, y_std, cfg.device)

        train_mse_hist.append(meter.avg)
        val_mse_hist.append(val_mse)
        val_mae_hist.append(mae)
        val_rmse_hist.append(rmse)
        val_r2_hist.append(r2)

        dev_points_iter.append(global_iter)
        dev_points_loss.append(val_mse)

        print(f"Epoch {epoch:03d} | train_MSEnorm={meter.avg:.4f} | "
              f"val_MAE={mae:.2f} | val_RMSE={rmse:.2f} | val_R2={r2:.3f} | ")

        # Early stopping
        if mae < best_mae - 1e-6:
            best_mae = mae; bad = 0
            torch.save({'model': model.state_dict(),
                        'y_mean': y_mean, 'y_std': y_std,
                        'img_size': cfg.img_size, 'cfg': cfg.__dict__},
                       'oralnet_mlp_Sigmoid_mse_best.pt')
            print("Saved checkpoint: oralnet_mlp_Sigmoid_mse_best.pt")
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    # Save training log
    log_df = pd.DataFrame({
        'epoch': list(range(1, len(train_mse_hist)+1)),
        'train_mse_norm': train_mse_hist,
        'val_mse_norm':   val_mse_hist,
        'val_mae':        val_mae_hist,
        'val_rmse':       val_rmse_hist,
        'val_r2':         val_r2_hist,
    })
    log_df.to_csv('training_log.csv', index=False)
    print("Saved: training_log.csv")

    # Plot: Loss per epoch
    plt.figure()
    plt.plot(log_df['epoch'], log_df['train_mse_norm'], label='Train MSE (normalized)')
    plt.plot(log_df['epoch'], log_df['val_mse_norm'],   label='Dev MSE (normalized)')
    plt.xlabel('Epoch'); plt.ylabel('Loss (MSE, normalized)')
    plt.title('Training vs Dev Loss (per epoch)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig('loss_curves.png', dpi=200)
    print("Saved: loss_curves.png")

    # Plot: Loss per iteration with dev checkpoints
    ma_win = max(1, int(cfg.iter_ma_window))
    train_iter_ma = moving_average(train_iter_loss, ma_win)
    plt.figure()
    plt.plot(iter_x, train_iter_ma, label=f'Train MSE (norm) — MA{ma_win}')
    plt.scatter(dev_points_iter, dev_points_loss, s=30, marker='o', label='Dev MSE (norm) @ epoch end')
    plt.xlabel('Iteration'); plt.ylabel('Loss (MSE, normalized)')
    plt.title('Cost function vs iterations (train batches + dev checkpoints)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig('loss_iter.png', dpi=200)
    print("Saved: loss_iter.png")

    # Plot: Dev metrics (MAE/RMSE)
    fig = plt.figure()
    plt.plot(log_df['epoch'], log_df['val_mae'],  label='Dev MAE')
    plt.plot(log_df['epoch'], log_df['val_rmse'], label='Dev RMSE')
    plt.twinx()
    plt.xlabel('Epoch'); plt.title('Dev Metrics over Epochs (MAE/RMSE)')
    fig.legend(loc='upper right'); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig('dev_metrics.png', dpi=200)
    print("Saved: dev_metrics.png")

    # Diagnostic plots
    scatter_pred_vs_true(model, val_ld, y_mean, y_std, cfg.device, out='scatter_dev.png')
    residual_hist(model, val_ld, y_mean, y_std, cfg.device, out='residual_hist.png')

# CLI
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=str, default='.')
    p.add_argument('--metadata', type=str, default='metadata.csv')
    p.add_argument('--img-size', type=int, default=96)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--weight-decay', type=float, default=2e-4)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--val-ratio', type=float, default=0.2, help="Validation split ratio (e.g., 0.2 = 80/20)")
    p.add_argument('--use-metadata-split', action='store_true', help="Use 'split' column from metadata if available")
    p.add_argument('--iter-ma-window', type=int, default=50, help='Moving average window for per-iteration curve')
    # Headerless CSV indices (defaults: id=0, calories=2)
    p.add_argument('--id-col-idx', type=int, default=0, help='(0-based) ID column index for headerless CSV')
    p.add_argument('--cal-col-idx', type=int, default=2, help='(0-based) calories column index for headerless CSV')
    # Robust CSV options
    p.add_argument('--sep', type=str, default=None, help="CSV separator (',', ';', '\\t', '|', r'\\s+'). Default: auto")
    p.add_argument('--force-no-header', action='store_true', help="Force headerless CSV mode")

    args = p.parse_args()

    cfg = TrainConfig(
        root=args.root, metadata=args.metadata,
        img_size=args.img_size, batch_size=args.batch_size,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        num_workers=args.num_workers, amp=(not args.no_amp),
        val_ratio=args.val_ratio, use_metadata_split=args.use_metadata_split,
        iter_ma_window=args.iter_ma_window, bin_width=args.bin_width,
        id_col_idx=args.id_col_idx, cal_col_idx=args.cal_col_idx,
        sep=args.sep, force_no_header=args.force_no_header
    )
    train(cfg)