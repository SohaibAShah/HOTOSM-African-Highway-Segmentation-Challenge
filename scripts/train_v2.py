#!/usr/bin/env python3
"""
Enhanced training script for HOTOSM African Highway Segmentation Challenge v2.
Key improvements over v1:
- clDice (topology-preserving) loss for better centreline connectivity
- Exponential Moving Average (EMA) model for robust inference
- Gradient accumulation for effective larger batch sizes
- More aggressive augmentations (Affine, CLAHE, GaussNoise)
- Proper validation with full metric evaluation every N epochs
- Support for resuming from checkpoint
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import copy
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.dataset import HighwayDataset, get_valid_transforms
from src.models import RoadSegmentationModel
from src.metrics import compute_buffered_centreline_stats, compute_micro_buffered_f1
from src.postprocessing import mask_to_wkt_multilinestring

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Enhanced Augmentations ──────────────────────────────────────────────
def get_train_transforms_v2(image_size: int = 256) -> A.Compose:
    """Stronger augmentations for domain generalization (OOD test set)."""
    return A.Compose([
        A.RandomCrop(height=image_size, width=image_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(
            scale=(0.85, 1.15),
            translate_percent=(-0.0625, 0.0625),
            rotate=(-45, 45),
            shear=(-10, 10),
            p=0.5
        ),
        # Color augmentations for OOD robustness (different African cities)
        A.OneOf([
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15, p=1.0),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
        ], p=0.7),
        A.OneOf([
            A.GaussNoise(std_range=(0.01, 0.05), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


# ── Topology-Preserving clDice Loss ────────────────────────────────────
def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Differentiable morphological erosion for soft skeleton extraction."""
    if len(img.shape) == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    else:
        p1 = -F.max_pool1d(-img, 3, 1, 1)
        return p1


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Differentiable morphological dilation for soft skeleton extraction."""
    if len(img.shape) == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    else:
        return F.max_pool1d(img, 3, 1, 1)


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skel(img: torch.Tensor, num_iter: int = 10) -> torch.Tensor:
    """Differentiable soft-skeleton via iterative erosion-opening."""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(num_iter):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class ClDiceBCELoss(nn.Module):
    """
    Combined BCE + Dice + clDice loss.
    clDice penalizes broken centrelines directly — topology-preserving.
    Reference: Shit et al., "clDice – a Novel Topology-Preserving Loss Function" (CVPR 2021)
    """
    def __init__(self, bce_weight: float = 0.3, dice_weight: float = 0.3,
                 cldice_weight: float = 0.4, smooth: float = 1e-6, skel_iter: int = 10):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight
        self.smooth = smooth
        self.skel_iter = skel_iter
        self.bce = nn.BCEWithLogitsLoss()

    def soft_dice(self, probs, targets):
        p_flat = probs.view(-1)
        t_flat = targets.view(-1)
        inter = (p_flat * t_flat).sum()
        return 1.0 - (2. * inter + self.smooth) / (p_flat.sum() + t_flat.sum() + self.smooth)

    def cl_dice(self, probs, targets):
        """Centreline Dice = 2*Tprec*Tsens / (Tprec + Tsens)."""
        skel_pred = soft_skel(probs, self.skel_iter)
        skel_gt = soft_skel(targets, self.skel_iter)

        tprec = ((skel_pred * targets).sum() + self.smooth) / (skel_pred.sum() + self.smooth)
        tsens = ((skel_gt * probs).sum() + self.smooth) / (skel_gt.sum() + self.smooth)
        cl_dice = 1.0 - 2.0 * tprec * tsens / (tprec + tsens + self.smooth)
        return cl_dice

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dice_loss = self.soft_dice(probs, targets)
        cldice_loss = self.cl_dice(probs, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss + self.cldice_weight * cldice_loss


# ── EMA Model ──────────────────────────────────────────────────────────
class EMAModel:
    """Exponential Moving Average of model weights for more stable inference."""
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model)
        self.model.eval()
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            for ema_p, model_p in zip(self.model.parameters(), model.parameters()):
                ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd)


# ── GPU Metrics ────────────────────────────────────────────────────────
def compute_gpu_metrics(logits, targets, threshold=0.5):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = (targets > 0).float()
    intersection = (preds * targets).sum().item()
    total_pred = preds.sum().item()
    total_target = targets.sum().item()
    union = total_pred + total_target - intersection
    iou = intersection / union if union > 0 else (1.0 if total_target == 0 else 0.0)
    dice = (2. * intersection) / (total_pred + total_target) if (total_pred + total_target) > 0 else (1.0 if total_target == 0 else 0.0)
    return iou, dice


# ── Training ───────────────────────────────────────────────────────────
def train_epoch(model, dataloader, criterion, optimizer, scaler, device, grad_accum_steps=1):
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for step_idx, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks) / grad_accum_steps

        scaler.scale(loss).backward()

        if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            _, dice = compute_gpu_metrics(logits, masks)

        actual_loss = loss.item() * grad_accum_steps
        running_loss += actual_loss * images.size(0)
        running_dice += dice * images.size(0)
        pbar.set_postfix(loss=f"{actual_loss:.4f}", dice=f"{dice:.4f}")

    n = len(dataloader.dataset)
    return running_loss / n, running_dice / n


def validate_epoch(model, dataloader, criterion, device, eval_buffered_f1=False, max_f1_samples=200):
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
    parser = argparse.ArgumentParser(description="Train Road Segmentation Model v2 (Enhanced)")
    parser.add_argument("--train-csv", type=str, default="data/raw/Train.csv")
    parser.add_argument("--img-dir", type=str, default="data/raw/images")
    parser.add_argument("--output-dir", type=str, default="configs/checkpoints")
    parser.add_argument("--arch", type=str, default="Unet")
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--eval-buffered-f1", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (effective BS = batch-size * grad-accum)")
    parser.add_argument("--mask-thickness", type=int, default=5)
    parser.add_argument("--loss", type=str, choices=["bce_dice", "cldice"], default="cldice")
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Data
    df = pd.read_csv(args.train_csv)
    df["has_road"] = ~df["geometry"].str.contains("EMPTY", na=True)
    print(f"[Data] Loaded {len(df):,} training records ({df['has_road'].mean()*100:.1f}% with roads).")

    train_df, val_df = train_test_split(df, test_size=args.val_split, stratify=df["has_road"], random_state=args.seed)
    print(f"[Data] Split: {len(train_df):,} train / {len(val_df):,} val")

    train_ds = HighwayDataset(train_df, Path(args.img_dir), transforms=get_train_transforms_v2(), mask_thickness=args.mask_thickness)
    val_ds = HighwayDataset(val_df, Path(args.img_dir), transforms=get_valid_transforms(), mask_thickness=args.mask_thickness)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    print(f"[Model] Initializing {args.arch} with {args.encoder} backbone...")
    model = RoadSegmentationModel(arch=args.arch, encoder_name=args.encoder).to(device)

    effective_bs = args.batch_size * args.grad_accum
    print(f"[Training] Effective batch size: {args.batch_size} × {args.grad_accum} = {effective_bs}")

    # Loss
    if args.loss == "cldice":
        criterion = ClDiceBCELoss(bce_weight=0.3, dice_weight=0.3, cldice_weight=0.4)
        print("[Loss] Using clDice + BCE + Dice (topology-preserving)")
    else:
        from src.models import BCEDiceLoss
        criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
        print("[Loss] Using BCE + Dice")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # EMA
    ema = EMAModel(model, decay=args.ema_decay) if args.use_ema else None
    if ema:
        print(f"[EMA] Enabled with decay={args.ema_decay}")

    # Resume
    start_epoch = 1
    best_score = -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        best_score = ckpt.get("best_score", -1.0)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"[Resume] Loaded checkpoint from epoch {start_epoch - 1} (best_score={best_score:.4f})")

    best_ckpt_name = f"best_{args.arch}_{args.encoder}.pth"
    best_ckpt_path = output_dir / best_ckpt_name
    ema_ckpt_path = output_dir / f"ema_{args.arch}_{args.encoder}.pth"

    print("\n" + "=" * 70)
    print(f"Starting Training: {args.epochs} epochs | BS {effective_bs} | LR {args.lr} | Loss {args.loss}")
    print("=" * 70)

    for epoch in range(start_epoch, args.epochs + 1):
        lr_now = optimizer.param_groups[0]['lr']
        print(f"\n--- Epoch {epoch:02d}/{args.epochs:02d} (LR={lr_now:.6f}) ---")

        train_loss, train_dice = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            grad_accum_steps=args.grad_accum
        )

        if ema:
            ema.update(model)

        # Evaluate with EMA model if available
        eval_model_state = ema.model if ema else model
        if ema:
            # Temporarily swap model for validation
            orig_state = model.state_dict()
            model.load_state_dict(ema.state_dict())

        # Full buffered F1 every 5 epochs, or last 3 epochs
        do_full_eval = (epoch % 5 == 0) or (epoch >= args.epochs - 2)
        val_loss, val_iou, val_dice, buf_f1 = validate_epoch(
            model, val_loader, criterion, device,
            eval_buffered_f1=args.eval_buffered_f1 and do_full_eval,
            max_f1_samples=250
        )

        if ema:
            model.load_state_dict(orig_state)

        scheduler.step()

        buf_f1_str = f" | Buf-F1={buf_f1:.4f}" if buf_f1 is not None else ""
        print(f"  Train: Loss={train_loss:.4f}, Dice={train_dice:.4f}")
        print(f"  Val:   Loss={val_loss:.4f}, IoU={val_iou:.4f}, Dice={val_dice:.4f}{buf_f1_str}")

        current_score = buf_f1 if buf_f1 is not None else val_dice
        if current_score > best_score:
            best_score = current_score
            save_dict = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "arch": args.arch,
                "encoder": args.encoder,
                "best_score": best_score,
                "val_dice": val_dice,
                "val_iou": val_iou,
                "loss_type": args.loss,
            }
            torch.save(save_dict, best_ckpt_path)
            print(f"  [*] New best model: {best_ckpt_name} (Score: {best_score:.4f})")

            if ema:
                ema_save_dict = {
                    "epoch": epoch,
                    "model_state_dict": ema.state_dict(),
                    "arch": args.arch,
                    "encoder": args.encoder,
                    "best_score": best_score,
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                    "loss_type": args.loss,
                }
                torch.save(ema_save_dict, ema_ckpt_path)
                print(f"  [*] EMA model saved: {ema_ckpt_path.name}")

    print("\n" + "=" * 70)
    print(f"Training Complete! Best Score: {best_score:.4f}")
    print(f"  Model checkpoint: {best_ckpt_path}")
    if ema:
        print(f"  EMA checkpoint:   {ema_ckpt_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
