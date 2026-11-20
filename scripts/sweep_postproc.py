#!/usr/bin/env python3
"""
Post-processing parameter sweep on validation set.
Optimizes (threshold, max_gap_px, min_component_pixels) for maximum Buffered F1.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.dataset import HighwayDataset, get_valid_transforms
from src.models import RoadSegmentationModel
from src.metrics import compute_buffered_centreline_stats, compute_micro_buffered_f1
from src.postprocessing import mask_to_wkt_multilinestring


def evaluate_postproc(val_loader, models, weights, device, threshold, max_gap_px, min_component_pixels, n_eval=200):
    stats_list = []
    evaluated = 0

    with torch.no_grad():
        for batch in val_loader:
            if evaluated >= n_eval:
                break
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].squeeze(1).numpy()
            mpps = batch["metres_per_pixel"].numpy()

            ensemble_probs = torch.zeros(images.size(0), 1, images.size(2), images.size(3), device=device)
            for model, w in zip(models, weights):
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(images)
                ensemble_probs += w * torch.sigmoid(logits)

            probs = ensemble_probs.squeeze(1).cpu().numpy()

            for i in range(len(images)):
                if evaluated >= n_eval:
                    break
                pred_wkt = mask_to_wkt_multilinestring(
                    probs[i],
                    threshold=threshold,
                    bridge_gaps=True,
                    max_gap_px=max_gap_px,
                    min_component_pixels=min_component_pixels
                )
                gt_wkt = mask_to_wkt_multilinestring(masks[i], threshold=0.5)
                stats = compute_buffered_centreline_stats(pred_wkt, gt_wkt, float(mpps[i]))
                stats_list.append(stats)
                evaluated += 1

    res = compute_micro_buffered_f1(stats_list)
    return res["buffered_f1"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    # Load data
    df = pd.read_csv("data/raw/Train.csv")
    df["has_road"] = ~df["geometry"].str.contains("EMPTY", na=True)
    _, val_df = train_test_split(df, test_size=0.15, stratify=df["has_road"], random_state=42)
    val_ds = HighwayDataset(val_df, Path("data/raw/images"), transforms=get_valid_transforms(), mask_thickness=5)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    # Load models (Tri-Model Ensemble)
    ckpts = [
        "configs/checkpoints/best_Unet_resnet34.pth",
        "configs/checkpoints/best_UnetPlusPlus_resnet34.pth",
        "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth"
    ]
    models = []
    for cp in ckpts:
        sd = torch.load(cp, map_location=device)
        m = RoadSegmentationModel(arch=sd["arch"], encoder_name=sd["encoder"]).to(device)
        m.load_state_dict(sd["model_state_dict"])
        m.eval()
        models.append(m)
    weights = [0.20, 0.45, 0.35]

    print("\nRunning Parameter Sweep across (threshold, max_gap_px):")
    best_f1 = 0
    best_params = None

    for th in [0.35, 0.38, 0.40, 0.42, 0.45]:
        for gap in [4, 6, 8, 10]:
            f1 = evaluate_postproc(val_loader, models, weights, device, threshold=th, max_gap_px=gap, min_component_pixels=10, n_eval=200)
            print(f"  Threshold={th:.2f}, MaxGap={gap:2d}px -> Buffered F1: {f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                best_params = (th, gap)

    print(f"\n[BEST] Threshold={best_params[0]:.2f}, MaxGap={best_params[1]}px -> F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
