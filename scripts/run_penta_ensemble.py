#!/usr/bin/env python3
"""
Penta-Model Ensemble Pipeline (CNN + Vision Transformer Hybrid):
Blends 5 diverse architectures:
1. U-Net (ResNet34)         - weight: 0.05 | Classic Skip Baseline
2. U-Net++ (ResNet34)       - weight: 0.30 | Dense Multi-Scale Nested Skips
3. DeepLabV3+ (ResNet34)    - weight: 0.20 | Atrous Spatial Pyramid Pooling (ASPP)
4. FPN (ResNet34)           - weight: 0.25 | Top-Down Feature Pyramid Network
5. SegFormer (mit_b0)       - weight: 0.20 | Hierarchical Self-Attention Vision Transformer

Evaluates with:
- 4-fold geometric Test-Time Augmentation (TTA)
- Optimized post-processing (threshold: 0.32, max_gap_px: 10)
"""

import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_ensemble_submission import run_ensemble_inference
from scripts.verify_submission import verify_submission

ARTIFACT_UPLOADS = Path("/mnt/c/Users/ASUS/.gemini/antigravity/brain/fffb73bb-a0cf-487c-8246-85e9b910b20f/browser_sandbox/uploads")
WINDOWS_DOWNLOADS = Path("/mnt/c/Users/ASUS/Downloads")


def main():
    print("=" * 70)
    print("STARTING PENTA-MODEL ENSEMBLE GENERATION (CNN + VISION TRANSFORMER)")
    print("Architectures: U-Net + U-Net++ + DeepLabV3+ + FPN + SegFormer(mit_b0)")
    print("Weights: [0.05, 0.30, 0.20, 0.25, 0.20] | Th: 0.32 | MaxGap: 10px")
    print("=" * 70)

    ckpts = [
        PROJECT_ROOT / "configs/checkpoints/best_Unet_resnet34.pth",
        PROJECT_ROOT / "configs/checkpoints/best_UnetPlusPlus_resnet34.pth",
        PROJECT_ROOT / "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth",
        PROJECT_ROOT / "configs/checkpoints/best_FPN_resnet34.pth",
        PROJECT_ROOT / "configs/checkpoints/best_Unet_mit_b0.pth"
    ]

    for cp in ckpts:
        if not cp.exists():
            raise FileNotFoundError(f"Missing checkpoint: {cp}")

    output_csv = PROJECT_ROOT / "submissions/sub_v7_penta_ensemble.csv"
    weights = [0.05, 0.30, 0.20, 0.25, 0.20]

    run_ensemble_inference(
        test_csv_path=PROJECT_ROOT / "data/raw/Test.csv",
        img_dir=PROJECT_ROOT / "data/raw/images",
        checkpoint_paths=ckpts,
        output_csv_path=output_csv,
        batch_size=16,
        threshold=0.32,
        min_component_pixels=10,
        bridge_gaps=True,
        max_gap_px=10,
        simplify_tolerance=0.60,
        use_tta=True,
        weights=weights
    )

    # Stage for browser subagent
    ARTIFACT_UPLOADS.mkdir(parents=True, exist_ok=True)
    staged_dest = ARTIFACT_UPLOADS / output_csv.name
    shutil.copy2(output_csv, staged_dest)
    print(f"\n[Staging] Staged for browser agent:\n  {staged_dest}")

    # Ensure in Downloads
    WINDOWS_DOWNLOADS.mkdir(parents=True, exist_ok=True)
    dl_dest = WINDOWS_DOWNLOADS / output_csv.name
    shutil.copy2(output_csv, dl_dest)
    print(f"[Downloads] Copied to Windows Downloads:\n  {dl_dest}")

    print("\n[Audit] Final verification:")
    verify_submission(output_csv, PROJECT_ROOT / "data/raw/Test.csv")
    print(f"\n[SUCCESS] Penta-Model Ensemble ready: {output_csv.name}")


if __name__ == "__main__":
    main()
