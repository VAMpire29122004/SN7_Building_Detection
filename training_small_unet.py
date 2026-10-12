"""
Train a small U-Net for building segmentation on the SN7 sample dataset.

Reads the manifest CSV produced by prepare_sn7_dataset.py (columns:
image_tile, mask_tile, source_image, building_pct, split) and trains a
from-scratch U-Net (no pretrained weights -- 384 tiles is nowhere near
enough data to fine-tune a large pretrained backbone meaningfully, and
avoids a torchvision weights download).

This is a "does the pipeline actually work end to end" sanity run, not a
real training run -- one sample AOI (384 tiles, 288 train / 48 val / 48
test) will overfit fast and won't generalize. The point here is to prove
tiles -> Dataset -> model -> loss -> metrics all connect correctly, before
pointing this same script at the full ~1,400-mosaic training set.

Usage:
    python train_sn7_unet.py --manifest path/to/manifest.csv --epochs 15
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SN7TileDataset(Dataset):
    """Loads (image_tile, mask_tile) GeoTIFF pairs listed in the manifest.

    Images are stored as 4-band uint8 (R, G, B, alpha/nodata). We drop the
    alpha band and keep RGB, since alpha is a nodata flag, not real signal,
    and keeping the model's input channels at 3 keeps things simple.
    """

    def __init__(self, manifest_df: pd.DataFrame, split: str):
        self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No rows found for split='{split}' in manifest")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        with rasterio.open(row["image_tile"]) as src:
            img = src.read()  # (bands, H, W), uint8

        with rasterio.open(row["mask_tile"]) as src:
            mask = src.read(1)  # (H, W), uint8, values 0/1

        img = img[:3].astype(np.float32) / 255.0   # drop alpha, scale to [0, 1]
        mask = mask.astype(np.float32)              # already 0/1

        img_t = torch.from_numpy(img)                # (3, H, W)
        mask_t = torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)

        return img_t, mask_t


# ---------------------------------------------------------------------------
# Small U-Net
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    """Compact U-Net -- 4 encoder levels, half the channel widths of a
    textbook U-Net, sized for a small dataset and modest compute."""

    def __init__(self, in_channels=3, out_channels=1, base_ch=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16)

        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, 2, stride=2)
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)  # raw logits, (B, 1, H, W)


# ---------------------------------------------------------------------------
# Loss + metrics
# ---------------------------------------------------------------------------

def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs_flat = probs.reshape(probs.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)
    intersection = (probs_flat * targets_flat).sum(dim=1)
    union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def bce_dice_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dice = dice_loss(logits, targets)
    return bce + dice


@torch.no_grad()
def iou_score(logits, targets, threshold=0.5, eps=1e-6):
    preds = (torch.sigmoid(logits) > threshold).float()
    preds_flat = preds.reshape(preds.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)
    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = ((preds_flat + targets_flat) > 0).float().sum(dim=1)
    iou = (intersection + eps) / (union + eps)
    return iou.mean().item()


# ---------------------------------------------------------------------------
# Preflight check -- catch stale/mismatched manifest paths before training starts
# ---------------------------------------------------------------------------

def validate_manifest_paths(df: pd.DataFrame, max_examples: int = 5):
    """Check every image_tile and mask_tile path in the manifest actually exists
    on disk. Fails fast with a clear report instead of crashing mid-epoch on a
    random missing file -- usually caused by a manifest from one OUTPUT_ROOT
    being loaded against tiles that live under a different OUTPUT_ROOT."""
    missing_img = [p for p in df["image_tile"] if not Path(p).exists()]
    missing_mask = [p for p in df["mask_tile"] if not Path(p).exists()]

    if missing_img or missing_mask:
        print("\n[FATAL] Manifest references files that don't exist on disk.")
        print(f"  missing image tiles: {len(missing_img)} / {len(df)}")
        print(f"  missing mask tiles:  {len(missing_mask)} / {len(df)}")
        for p in (missing_img + missing_mask)[:max_examples]:
            print(f"    missing: {p}")
        print(
            "\n  This almost always means the manifest was generated with a different\n"
            "  OUTPUT_ROOT than where the tiles actually live now (e.g. mixing a run\n"
            "  that used '...\\project6\\processed' with one that used\n"
            "  '...\\project6\\playground\\processed'). Regenerate the manifest and\n"
            "  tiles together, from a single clean run, into one consistent folder."
        )
        raise SystemExit(1)

    print(f"  preflight check passed: all {len(df)} image/mask tile paths exist on disk")


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------

def format_duration(seconds: float) -> str:
    """e.g. 125.3 -> '2m05s', 3701 -> '1h01m'"""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def run_epoch(model, loader, optimizer, device, train: bool, desc: str = ""):
    model.train() if train else model.eval()
    total_loss, total_iou, n_batches = 0.0, 0.0, 0

    torch.set_grad_enabled(train)
    pbar = tqdm(loader, desc=desc, leave=False, unit="batch")
    for imgs, masks in pbar:
        imgs, masks = imgs.to(device), masks.to(device)

        if train:
            optimizer.zero_grad()

        logits = model(imgs)
        loss = bce_dice_loss(logits, masks)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        total_iou += iou_score(logits, masks)
        n_batches += 1

        # running averages shown live on the progress bar
        pbar.set_postfix(loss=f"{total_loss / n_batches:.4f}", iou=f"{total_iou / n_batches:.4f}")
    torch.set_grad_enabled(True)

    return total_loss / n_batches, total_iou / n_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True,
                         help="Path to manifest/dataset_sn7 CSV (columns: image_tile, mask_tile, split)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-ch", type=int, default=32, help="U-Net base channel width")
    parser.add_argument("--out-dir", type=str, default="./training_output")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv(args.manifest)
    print(f"Loaded manifest with {len(df)} tiles: "
          f"{(df.split=='train').sum()} train / {(df.split=='val').sum()} val / {(df.split=='test').sum()} test")

    validate_manifest_paths(df)

    train_ds = SN7TileDataset(df, "train")
    val_ds = SN7TileDataset(df, "val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    model = SmallUNet(in_channels=3, out_channels=1, base_ch=args.base_ch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_iou = -1.0
    history = []
    run_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_iou = run_epoch(model, train_loader, optimizer, device, train=True,
                                           desc=f"epoch {epoch}/{args.epochs} [train]")
        val_loss, val_iou = run_epoch(model, val_loader, optimizer, device, train=False,
                                       desc=f"epoch {epoch}/{args.epochs} [val]")

        epoch_time = time.time() - epoch_start
        elapsed = time.time() - run_start
        avg_epoch_time = elapsed / epoch
        eta = avg_epoch_time * (args.epochs - epoch)

        history.append({"epoch": epoch, "train_loss": train_loss, "train_iou": train_iou,
                         "val_loss": val_loss, "val_iou": val_iou, "epoch_seconds": epoch_time})

        print(f"epoch {epoch:3d}/{args.epochs}  "
              f"train_loss {train_loss:.4f}  train_iou {train_iou:.4f}  "
              f"val_loss {val_loss:.4f}  val_iou {val_iou:.4f}  "
              f"[{epoch_time:.1f}s/epoch, elapsed {format_duration(elapsed)}, "
              f"eta {format_duration(eta)}]")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            print(f"  -> new best val_iou {val_iou:.4f}, saved checkpoint")

    total_time = time.time() - run_start
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    print(f"\nDone in {format_duration(total_time)}. Best val IoU: {best_val_iou:.4f}")
    print(f"Checkpoint + history saved to {out_dir}/")


if __name__ == "__main__":
    main()