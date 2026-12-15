#!/usr/bin/env python3
"""
Full Test Submission Generator for HOTOSM African Highway Segmentation Challenge.

Features:
- Runs batched inference on 256x256 test tiles.
- Applies topology-preserving post-processing (skeletonization, gap bridging, simplification).
- Formats geometries into compliant WKT MULTILINESTRING.
- Validates the generated submission with verify_submission.py.
- Auto-exports copy to Windows Downloads for direct Zindi web upload.
"""

import sys
from pathlib import Path

# Add project root to path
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

def run_inference(
    test_csv_path: Path,
    img_dir: Path,
    checkpoint_path: Path,
    output_csv_path: Path,
    batch_size: int = 32,
    threshold: float = 0.45,
    min_component_pixels: int = 12,
    bridge_gaps: bool = False,
    simplify_tolerance: float = 0.60
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    # Load test DataFrame
    test_df = pd.read_csv(test_csv_path)
    print(f"[Test Data] Loaded {len(test_df):,} test tiles from {test_csv_path}")

    # Dataset & DataLoader
    test_ds = HighwayDataset(test_df, img_dir, transforms=get_valid_transforms(), is_test=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Load Model
    print(f"[Model] Loading weights from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    arch = ckpt.get("arch", "Unet")
    encoder = ckpt.get("encoder", "resnet34")
    model = RoadSegmentationModel(arch=arch, encoder_name=encoder).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = []

    print("[Inference] Generating road network predictions...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            images = batch["image"].to(device)
            tile_ids = batch["ID"]

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)

            probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()

            for i in range(len(images)):
                t_id = tile_ids[i]
                prob_map = probs[i]
                wkt_str = mask_to_wkt_multilinestring(
                    prob_map=prob_map,
                    threshold=threshold,
                    min_component_pixels=min_component_pixels,
                    bridge_gaps=bridge_gaps,
                    simplify_tolerance=simplify_tolerance
                )
                results.append({"ID": t_id, "geometry": wkt_str})

    results_df = pd.DataFrame(results)

    # Export submission
    saved_path = export_submission(results_df, output_csv_path, copy_to_windows_downloads=True)

    # Pre-submission verification
    print("\n[Verification] Running pre-submission audit protocol...")
    verify_submission(saved_path, test_csv_path)
    print("\n[SUCCESS] Pipeline completed. Ready for submission.")

def generate_empty_baseline(test_csv_path: Path, output_csv_path: Path):
    """
    Generates a baseline submission with 'MULTILINESTRING EMPTY' for all test tiles.
    Used to test formatting compliance and leaderboard pipeline.
    """
    test_df = pd.read_csv(test_csv_path)
    print(f"[Baseline] Generating baseline submission for {len(test_df):,} tiles...")
    df_out = pd.DataFrame()
    df_out["ID"] = test_df["ID"]
    df_out["geometry"] = "MULTILINESTRING EMPTY"
    
    saved_path = export_submission(df_out, output_csv_path, copy_to_windows_downloads=True)
    verify_submission(saved_path, test_csv_path)
    print("[SUCCESS] Empty baseline generated and verified successfully.")

def main():
    parser = argparse.ArgumentParser(description="Generate submission for HOTOSM Highway Segmentation Challenge")
    parser.add_argument("--test-csv", type=str, default="data/raw/Test.csv")
    parser.add_argument("--img-dir", type=str, default="data/raw/images")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default="submissions/sub_v1.csv", help="Output submission CSV")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--min-component-pixels", type=int, default=12)
    parser.add_argument("--simplify", type=float, default=0.60)
    parser.add_argument("--bridge-gaps", action="store_true", default=False)
    parser.add_argument("--empty-baseline", action="store_true", help="Generate an empty baseline to verify formatting")
    args = parser.parse_args()

    test_csv_path = Path(args.test_csv)
    output_path = Path(args.output)

    if args.empty_baseline:
        if not test_csv_path.exists():
            print(f"[ERROR] Test CSV not found at {test_csv_path}")
            return
        generate_empty_baseline(test_csv_path, output_path)
        return

    if not args.checkpoint:
        print("[ERROR] Please provide --checkpoint path or pass --empty-baseline to test pipeline.")
        return

    run_inference(
        test_csv_path=test_csv_path,
        img_dir=Path(args.img_dir),
        checkpoint_path=Path(args.checkpoint),
        output_csv_path=output_path,
        batch_size=args.batch_size,
        threshold=args.threshold,
        min_component_pixels=args.min_component_pixels,
        bridge_gaps=args.bridge_gaps,
        simplify_tolerance=args.simplify
    )

if __name__ == "__main__":
    main()
