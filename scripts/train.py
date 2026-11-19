#!/usr/bin/env python3
"""
High-performance training script for HOTOSM African Highway Segmentation Challenge.
Features:
- Fast GPU-accelerated BCE + Dice training and validation.
- Mixed precision (AMP) with Gradient Scaling.
- Cosine Annealing learning rate schedule.
- Periodic 1m Buffered Centreline F1 evaluation.
- Auto-checkpointing best models to configs/checkpoints/.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.dataset import HighwayDataset, get_train_transforms, get_valid_transforms
from src.models import RoadSegmentationModel, BCEDiceLoss
from src.metrics import compute_buffered_centreline_stats, compute_micro_buffered_f1
from src.postprocessing import mask_to_wkt_multilinestring

def compute_gpu_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """Computes exact pixel-level Intersection-over-Union (IoU) and Dice on GPU."""
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = (targets > 0).float()

    intersection = (preds * targets).sum().item()
    total_pred = preds.sum().item()
    total_target = targets.sum().item()
    union = total_pred + total_target - intersection

    iou = intersection / union if union > 0 else (1.0 if total_target == 0 else 0.0)
    dice = (2.0 * intersection) / (total_pred + total_target) if (total_pred + total_target) > 0 else (1.0 if total_target == 0 else 0.0)
    return iou, dice

def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    running_dice = 0.0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            _, dice = compute_gpu_metrics(logits, masks)

        running_loss += loss.item() * images.size(0)
        running_dice += dice * images.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{dice:.4f}")

    n = len(dataloader.dataset)
    return running_loss / n, running_dice / n

def validate_epoch(model, dataloader, criterion, device, eval_buffered_f1: bool = False, max_f1_samples: int = 150):
    model.eval()
    running_loss = 0.0
    running_iou = 0.0
    running_dice = 0.0
    stats_list = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validating", leave=False)
        f1_evaluated = 0

        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            mpps = batch["metres_per_pixel"].numpy()

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, masks)

            iou, dice = compute_gpu_metrics(logits, masks)
            running_loss += loss.item() * images.size(0)
            running_iou += iou * images.size(0)
            running_dice += dice * images.size(0)

            # Optional buffered F1 sample evaluation
            if eval_buffered_f1 and f1_evaluated < max_f1_samples:
                probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                gt_masks = masks.squeeze(1).cpu().numpy()
                for i in range(len(images)):
                    if f1_evaluated >= max_f1_samples:
                        break
                    pred_wkt = mask_to_wkt_multilinestring(probs[i], threshold=0.45)
                    gt_wkt = mask_to_wkt_multilinestring(gt_masks[i], threshold=0.5)
                    stats = compute_buffered_centreline_stats(pred_wkt, gt_wkt, float(mpps[i]))
                    stats_list.append(stats)
                    f1_evaluated += 1

    n = len(dataloader.dataset)
    val_loss = running_loss / n
    val_iou = running_iou / n
    val_dice = running_dice / n

    buffered_f1 = None
    if stats_list:
        res = compute_micro_buffered_f1(stats_list)
        buffered_f1 = res["buffered_f1"]

    return val_loss, val_iou, val_dice, buffered_f1

def main():
    parser = argparse.ArgumentParser(description="Train Road Segmentation Model")
    parser.add_argument("--train-csv", type=str, default="data/raw/Train.csv")
    parser.add_argument("--img-dir", type=str, default="data/raw/images")
    parser.add_argument("--output-dir", type=str, default="configs/checkpoints")
    parser.add_argument("--arch", type=str, default="Unet")
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--eval-buffered-f1", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    train_csv_path = Path(args.train_csv)
    if not train_csv_path.exists():
        print(f"[ERROR] Train.csv not found at: {train_csv_path}")
        return

    df = pd.read_csv(train_csv_path)
    df["has_road"] = ~df["geometry"].str.contains("EMPTY", na=True)
    print(f"[Data] Loaded {len(df):,} training records ({df['has_road'].mean()*100:.1f}% with roads).")

    # Stratified split
    train_df, val_df = train_test_split(df, test_size=args.val_split, stratify=df["has_road"], random_state=args.seed)
    print(f"[Data] Split into {len(train_df):,} train and {len(val_df):,} val samples.")

    # Datasets & Loaders
    train_ds = HighwayDataset(train_df, Path(args.img_dir), transforms=get_train_transforms(), mask_thickness=5)
    val_ds = HighwayDataset(val_df, Path(args.img_dir), transforms=get_valid_transforms(), mask_thickness=5)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Model & Optimization
    print(f"[Model] Initializing {args.arch} with {args.encoder} backbone...")
    model = RoadSegmentationModel(arch=args.arch, encoder_name=args.encoder).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -1.0
    best_ckpt_path = output_dir / f"best_{args.arch}_{args.encoder}.pth"

    print("\n" + "="*60)
    print(f"Starting Training: {args.epochs} epochs | Batch size {args.batch_size} | LR {args.lr}")
    print("="*60)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_iou, val_dice, buf_f1 = validate_epoch(
            model, val_loader, criterion, device, eval_buffered_f1=args.eval_buffered_f1
        )
        scheduler.step()

        buf_f1_str = f" | Buffered F1={buf_f1:.4f}" if buf_f1 is not None else ""
        print(f"Epoch {epoch:02d}/{args.epochs:02d}: "
              f"Train Loss={train_loss:.4f}, Dice={train_dice:.4f} | "
              f"Val Loss={val_loss:.4f}, IoU={val_iou:.4f}, Dice={val_dice:.4f}{buf_f1_str}")

        # Track score
        current_score = buf_f1 if buf_f1 is not None else val_dice
        if current_score > best_score:
            best_score = current_score
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "arch": args.arch,
                "encoder": args.encoder,
                "best_score": best_score,
                "val_dice": val_dice,
                "val_iou": val_iou
            }, best_ckpt_path)
            print(f"  [*] New best model saved: {best_ckpt_path.name} (Score: {best_score:.4f})")

    print("\n" + "="*60)
    print(f"Training Complete! Best Score: {best_score:.4f} saved at {best_ckpt_path}")
    print("="*60)

if __name__ == "__main__":
    main()
