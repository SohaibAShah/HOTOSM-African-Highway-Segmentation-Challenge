#!/usr/bin/env python3
"""
Test advanced topology-preserving post-processing:
1. Endpoint-to-Endpoint bridging (max_gap_px)
2. Endpoint-to-Road (T-junction) bridging
3. Spur / whisker pruning (removes short dangling dead ends < min_spur_len)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import cv2
from scipy.spatial import cKDTree
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.dataset import HighwayDataset, get_valid_transforms
from src.models import RoadSegmentationModel
from src.metrics import compute_buffered_centreline_stats, compute_micro_buffered_f1
from src.postprocessing import thin_mask, extract_paths
from shapely.geometry import MultiLineString, LineString
from shapely import to_wkt


def bridge_and_snap(skeleton: np.ndarray, max_gap_px: int = 10, snap_to_edges: bool = True) -> np.ndarray:
    if skeleton.sum() == 0:
        return skeleton

    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    filtered = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
    ey, ex = np.where(filtered == 11)
    if len(ex) == 0:
        return skeleton

    endpoints = np.column_stack((ex, ey))
    out = skeleton.copy()

    # 1. Endpoint to endpoint bridging
    if len(endpoints) >= 2:
        ep_tree = cKDTree(endpoints)
        pairs = ep_tree.query_pairs(r=max_gap_px)
        for i, j in pairs:
            pt1 = tuple(endpoints[i])
            pt2 = tuple(endpoints[j])
            cv2.line(out, pt1, pt2, color=1, thickness=1)

    # 2. Endpoint to edge (T-junction) snapping
    if snap_to_edges:
        all_y, all_x = np.where(skeleton > 0)
        all_pts = np.column_stack((all_x, all_y))
        all_tree = cKDTree(all_pts)
        
        # For each endpoint, query nearest road points within max_gap_px
        for pt in endpoints:
            dists, idxs = all_tree.query(pt, k=min(15, len(all_pts)), distance_upper_bound=max_gap_px)
            # Find closest point that is not directly connected (distance > 2.5 px)
            for d, idx in zip(dists, idxs):
                if 2.5 <= d <= max_gap_px and idx < len(all_pts):
                    target = tuple(all_pts[idx])
                    cv2.line(out, tuple(pt), target, color=1, thickness=1)
                    break

    # Re-thin to ensure 1-pixel width
    padded = np.pad(out, 1, mode='constant')
    thinned = thin_mask(padded)[1:-1, 1:-1]
    return (thinned > 0).astype(np.uint8)


def mask_to_wkt_advanced(
    prob_map: np.ndarray,
    threshold: float = 0.32,
    min_component_pixels: int = 15,
    max_gap_px: int = 10,
    min_spur_len: int = 3,
    simplify_tolerance: float = 0.60
) -> str:
    binary = (prob_map >= threshold).astype(np.uint8)
    if binary.sum() == 0:
        return "MULTILINESTRING EMPTY"

    # Remove small components
    from scipy.ndimage import label
    labeled, num_features = label(binary)
    if num_features > 0:
        sizes = np.bincount(labeled.ravel())
        mask_sizes = sizes > min_component_pixels
        mask_sizes[0] = 0
        binary = mask_sizes[labeled].astype(np.uint8)

    if binary.sum() == 0:
        return "MULTILINESTRING EMPTY"

    # Thinning
    padded = np.pad(binary, 1, mode='constant')
    skeleton = thin_mask(padded)[1:-1, 1:-1]
    skeleton = (skeleton > 0).astype(np.uint8)

    # Bridge and snap
    skeleton = bridge_and_snap(skeleton, max_gap_px=max_gap_px, snap_to_edges=True)

    # Extract paths and prune short spurs
    paths = list(extract_paths(skeleton))
    lines = []
    for p in paths:
        if len(p) < 2:
            continue
        # If it's a short dangling spur (< min_spur_len vertices), skip
        if len(p) <= min_spur_len:
            continue
        coords = [(col, row) for row, col in p]
        lines.append(LineString(coords))

    if not lines:
        return "MULTILINESTRING EMPTY"

    mls = MultiLineString(lines)
    if simplify_tolerance > 0:
        mls = mls.simplify(simplify_tolerance, preserve_topology=True)
    if mls.is_empty:
        return "MULTILINESTRING EMPTY"
    return to_wkt(mls, rounding_precision=2)


def main():
    print("Testing advanced topology-preserving post-processing...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load 4 models
    ckpts = [
        "configs/checkpoints/best_Unet_resnet34.pth",
        "configs/checkpoints/best_UnetPlusPlus_resnet34.pth",
        "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth",
        "configs/checkpoints/best_FPN_resnet34.pth"
    ]
    models = []
    for cp in ckpts:
        sd = torch.load(cp, map_location=device)
        m = RoadSegmentationModel(arch=sd["arch"], encoder_name=sd["encoder"]).to(device)
        m.load_state_dict(sd["model_state_dict"])
        m.eval()
        models.append(m)
    weights = [0.10, 0.35, 0.25, 0.30]
    print(f"Loaded {len(models)} models with weights {weights}")

    # Data
    df = pd.read_csv("data/raw/Train.csv")
    df["has_road"] = ~df["geometry"].str.contains("EMPTY", na=True)
    _, val_df = train_test_split(df, test_size=0.15, stratify=df["has_road"], random_state=42)
    val_ds = HighwayDataset(val_df, Path("data/raw/images"), transforms=get_valid_transforms(), mask_thickness=5)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)

    # Evaluate on 150 samples
    stats_standard = []
    stats_advanced = []
    evaluated = 0

    with torch.no_grad():
        for batch in val_loader:
            if evaluated >= 150:
                break
            images = batch["image"].to(device)
            masks = batch["mask"].squeeze(1).numpy()
            mpps = batch["metres_per_pixel"].numpy()

            ensemble_probs = torch.zeros(images.size(0), 1, images.size(2), images.size(3), device=device)
            for m, w in zip(models, weights):
                with torch.amp.autocast("cuda"):
                    ensemble_probs += w * torch.sigmoid(m(images))

            probs = ensemble_probs.squeeze(1).cpu().numpy()

            for i in range(len(images)):
                if evaluated >= 150:
                    break
                p = probs[i]
                m = masks[i]
                mpp = float(mpps[i])
                gt_wkt = mask_to_wkt_advanced(m, threshold=0.5, min_component_pixels=5, max_gap_px=0, min_spur_len=0)

                # Standard postproc (v5 baseline)
                from src.postprocessing import mask_to_wkt_multilinestring
                wkt_std = mask_to_wkt_multilinestring(p, threshold=0.32, bridge_gaps=True, max_gap_px=10, min_component_pixels=10)
                stats_standard.append(compute_buffered_centreline_stats(wkt_std, gt_wkt, mpp))

                # Advanced postproc (T-junction snap + spur pruning)
                wkt_adv = mask_to_wkt_advanced(p, threshold=0.32, min_component_pixels=15, max_gap_px=10, min_spur_len=3)
                stats_advanced.append(compute_buffered_centreline_stats(wkt_adv, gt_wkt, mpp))
                evaluated += 1

    res_std = compute_micro_buffered_f1(stats_standard)
    res_adv = compute_micro_buffered_f1(stats_advanced)

    print("\n" + "="*50)
    print(f"Standard Postproc F1: {res_std['buffered_f1']:.4f}")
    print(f"Advanced Postproc F1: {res_adv['buffered_f1']:.4f}")
    diff = res_adv['buffered_f1'] - res_std['buffered_f1']
    print(f"Difference: {diff:+.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
