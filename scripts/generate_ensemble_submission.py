#!/usr/bin/env python3
"""
Ensemble + TTA submission generator.
Averages probability maps from multiple model checkpoints with optional TTA.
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


def tta_predict_single_model(model, images, device):
    """4-fold geometric TTA for one model."""
    augmentations = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[2, 3]),
    ]
    reverse_augmentations = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[2, 3]),
    ]

    all_probs = []
    with torch.no_grad():
        for aug_fn, rev_fn in zip(augmentations, reverse_augmentations):
            augmented = aug_fn(images)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(augmented)
            probs = torch.sigmoid(logits)
            probs = rev_fn(probs)
            all_probs.append(probs)

    return torch.stack(all_probs, dim=0).mean(dim=0)


def load_model(checkpoint_path, device):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    arch = ckpt.get("arch", "Unet")
    encoder = ckpt.get("encoder", "resnet34")
    model = RoadSegmentationModel(arch=arch, encoder_name=encoder,
                                  input_scale=ckpt.get("input_scale", 1.0),
                                  encoder_weights=None).to(device)  # all weights come from the checkpoint
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded {arch}+{encoder} from {checkpoint_path.name} (epoch {ckpt.get('epoch', '?')}, score {ckpt.get('best_score', '?')})")
    return model


def run_ensemble_inference(
    test_csv_path: Path,
    img_dir: Path,
    checkpoint_paths: list,
    output_csv_path: Path,
    batch_size: int = 16,
    threshold: float = 0.40,
    min_component_pixels: int = 10,
    bridge_gaps: bool = True,
    max_gap_px: int = 6,
    simplify_tolerance: float = 0.60,
    use_tta: bool = True,
    weights: list = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    # Load models
    print(f"\n[Models] Loading {len(checkpoint_paths)} models...")
    models = []
    for cp in checkpoint_paths:
        models.append(load_model(Path(cp), device))

    if weights is None:
        weights = [1.0 / len(models)] * len(models)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]
    print(f"[Weights] {weights}")

    # Data
    test_df = pd.read_csv(test_csv_path)
    print(f"[Test Data] {len(test_df):,} test tiles")

    test_ds = HighwayDataset(test_df, img_dir, transforms=get_valid_transforms(), is_test=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    results = []
    mode_str = "TTA Ensemble" if use_tta else "Ensemble"
    print(f"\n[Inference] {mode_str} with {len(models)} models...")

    for batch in tqdm(test_loader, desc=mode_str):
        images = batch["image"].to(device, non_blocking=True)
        tile_ids = batch["ID"]

        # Ensemble: weighted average of all models' probability maps
        ensemble_probs = torch.zeros(images.size(0), 1, images.size(2), images.size(3), device=device)

        for model, weight in zip(models, weights):
            if use_tta:
                probs = tta_predict_single_model(model, images, device)
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                        logits = model(images)
                    probs = torch.sigmoid(logits)
            ensemble_probs += weight * probs

        avg_probs = ensemble_probs.squeeze(1).cpu().numpy()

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

    print("\n[Verification]")
    verify_submission(saved_path, test_csv_path)
    print(f"\n[SUCCESS] {mode_str} submission ready: {saved_path}")


def main():
    parser = argparse.ArgumentParser(description="Ensemble Submission Generator")
    parser.add_argument("--test-csv", type=str, default="data/raw/Test.csv")
    parser.add_argument("--img-dir", type=str, default="data/raw/images")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Paths to model checkpoints")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Model weights (must match number of checkpoints)")
    parser.add_argument("--output", type=str, default="submissions/sub_ensemble.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--min-component-pixels", type=int, default=10)
    parser.add_argument("--bridge-gaps", action="store_true", default=True)
    parser.add_argument("--max-gap-px", type=int, default=6)
    parser.add_argument("--simplify", type=float, default=0.60)
    parser.add_argument("--no-tta", action="store_true", help="Disable TTA")
    args = parser.parse_args()

    if args.weights and len(args.weights) != len(args.checkpoints):
        raise ValueError("Number of weights must match number of checkpoints")

    run_ensemble_inference(
        test_csv_path=Path(args.test_csv),
        img_dir=Path(args.img_dir),
        checkpoint_paths=args.checkpoints,
        output_csv_path=Path(args.output),
        batch_size=args.batch_size,
        threshold=args.threshold,
        min_component_pixels=args.min_component_pixels,
        bridge_gaps=args.bridge_gaps,
        max_gap_px=args.max_gap_px,
        simplify_tolerance=args.simplify,
        use_tta=not args.no_tta,
        weights=args.weights,
    )


if __name__ == "__main__":
    main()
