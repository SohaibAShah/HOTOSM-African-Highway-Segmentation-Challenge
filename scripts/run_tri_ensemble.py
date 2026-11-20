#!/usr/bin/env python3
"""
Tri-Model Ensemble Pipeline:
Blends:
1. U-Net (ResNet34) - Receptive Field: Standard Skip
2. U-Net++ (ResNet34) - Receptive Field: Dense Nested Multi-scale Skip
3. DeepLabV3+ (ResNet34) - Receptive Field: Atrous Spatial Pyramid Pooling (ASPP)

Applies 4-fold geometric TTA + topological gap bridging.
Stages output directly for the browser agent and downloads.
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
    print("STARTING TRI-MODEL ENSEMBLE GENERATION (U-Net + U-Net++ + DeepLabV3+)")
    print("=" * 70)

    ckpt1 = PROJECT_ROOT / "configs/checkpoints/best_Unet_resnet34.pth"
    ckpt2 = PROJECT_ROOT / "configs/checkpoints/best_UnetPlusPlus_resnet34.pth"
    ckpt3 = PROJECT_ROOT / "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth"

    for cp in [ckpt1, ckpt2, ckpt3]:
        if not cp.exists():
            raise FileNotFoundError(f"Missing checkpoint: {cp}")

    output_csv = PROJECT_ROOT / "submissions/sub_v4_tri_ensemble.csv"

    print("\n[Ensemble Models & Weights]")
    print(f"  1. {ckpt1.name} (weight: 0.20)")
    print(f"  2. {ckpt2.name} (weight: 0.45)")
    print(f"  3. {ckpt3.name} (weight: 0.35)")

    # Weights reflect validation performance: Unet++ (0.5093) > DeepLabV3+ (0.5038) > Unet (0.4837)
    weights = [0.20, 0.45, 0.35]

    run_ensemble_inference(
        test_csv_path=PROJECT_ROOT / "data/raw/Test.csv",
        img_dir=PROJECT_ROOT / "data/raw/images",
        checkpoint_paths=[ckpt1, ckpt2, ckpt3],
        output_csv_path=output_csv,
        batch_size=16,
        threshold=0.40,
        min_component_pixels=10,
        bridge_gaps=True,
        max_gap_px=6,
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
    print(f"\n[SUCCESS] Tri-Model Ensemble ready: {output_csv.name}")


if __name__ == "__main__":
    main()
