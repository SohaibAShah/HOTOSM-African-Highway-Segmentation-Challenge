#!/usr/bin/env python3
"""
Test-Time Augmentation (TTA) + Topological Gap Bridging submission generator.

Generates predictions by averaging probability maps across 4 augmentations:
1. Original
2. Horizontal flip
3. Vertical flip
4. Rotate 180°

Then applies topology-preserving post-processing with endpoint gap bridging.
"""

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
from tqdm import tqdm

from src.dataset import HighwayDataset, get_valid_transforms
from src.models import RoadSegmentationModel
from src.postprocessing import mask_to_wkt_multilinestring
from src.utils import export_submission
from scripts.verify_submission import verify_submission


def tta_predict(model, images, device):
    """
    Test-Time Augmentation: average predictions across 4 geometric transforms.
    Input: images (B, C, H, W) tensor
    Output: averaged probability maps (B, H, W) numpy array
    """
    model.eval()
    all_probs = []

    augmentations = [
        lambda x: x,                                    # Original
        lambda x: torch.flip(x, dims=[3]),               # Horizontal flip
        lambda x: torch.flip(x, dims=[2]),               # Vertical flip
        lambda x: torch.flip(x, dims=[2, 3]),            # Rotate 180
    ]

    reverse_augmentations = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[2, 3]),
    ]

    with torch.no_grad():
        for aug_fn, rev_fn in zip(augmentations, reverse_augmentations):
            augmented = aug_fn(images)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(augmented)
            probs = torch.sigmoid(logits)
            # Reverse the augmentation on the output
            probs = rev_fn(probs)
            all_probs.append(probs)

    # Average across augmentations
    avg_probs = torch.stack(all_probs, dim=0).mean(dim=0)
    return avg_probs.squeeze(1).cpu().numpy()


def run_tta_inference(
    test_csv_path: Path,
    img_dir: Path,
    checkpoint_path: Path,
    output_csv_path: Path,
    batch_size: int = 32,
    threshold: float = 0.40,
    min_component_pixels: int = 10,
    bridge_gaps: bool = True,
    max_gap_px: int = 6,
    simplify_tolerance: float = 0.60
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    test_df = pd.read_csv(test_csv_path)
    print(f"[Test Data] Loaded {len(test_df):,} test tiles")

    test_ds = HighwayDataset(test_df, img_dir, transforms=get_valid_transforms(), is_test=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"[Model] Loading weights from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    arch = ckpt.get("arch", "Unet")
    encoder = ckpt.get("encoder", "resnet34")
    model = RoadSegmentationModel(arch=arch, encoder_name=encoder).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = []

    print(f"[Inference] Running 4-fold TTA + gap bridging (threshold={threshold}, bridge_gaps={bridge_gaps}, max_gap={max_gap_px}px)...")
    for batch in tqdm(test_loader, desc="TTA Inference"):
        images = batch["image"].to(device, non_blocking=True)
        tile_ids = batch["ID"]

        avg_probs = tta_predict(model, images, device)

        for i in range(len(images)):
            t_id = tile_ids[i]
            prob_map = avg_probs[i]
            wkt_str = mask_to_wkt_multilinestring(
                prob_map=prob_map,
                threshold=threshold,
                min_component_pixels=min_component_pixels,
                bridge_gaps=bridge_gaps,
                max_gap_px=max_gap_px,
                simplify_tolerance=simplify_tolerance
            )
            results.append({"ID": t_id, "geometry": wkt_str})

    results_df = pd.DataFrame(results)
    saved_path = export_submission(results_df, output_csv_path, copy_to_windows_downloads=True)

    print("\n[Verification] Running pre-submission audit...")
    verify_submission(saved_path, test_csv_path)
    print("\n[SUCCESS] TTA submission ready.")


def main():
    parser = argparse.ArgumentParser(description="Generate TTA submission")
    parser.add_argument("--test-csv", type=str, default="data/raw/Test.csv")
    parser.add_argument("--img-dir", type=str, default="data/raw/images")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="submissions/sub_v2_tta_bridge.csv")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--min-component-pixels", type=int, default=10)
    parser.add_argument("--bridge-gaps", action="store_true", default=True)
    parser.add_argument("--max-gap-px", type=int, default=6)
    parser.add_argument("--simplify", type=float, default=0.60)
    args = parser.parse_args()

    run_tta_inference(
        test_csv_path=Path(args.test_csv),
        img_dir=Path(args.img_dir),
        checkpoint_path=Path(args.checkpoint),
        output_csv_path=Path(args.output),
        batch_size=args.batch_size,
        threshold=args.threshold,
        min_component_pixels=args.min_component_pixels,
        bridge_gaps=args.bridge_gaps,
        max_gap_px=args.max_gap_px,
        simplify_tolerance=args.simplify
    )


if __name__ == "__main__":
    main()
