#!/usr/bin/env python3
"""
Automated end-to-end pipeline:
1. Verifies model checkpoints
2. Generates Dual-Model TTA + Gap Bridging Ensemble
3. Stages the file for the browser agent in browser_sandbox/uploads/
4. Copies to Windows Downloads for redundancy
5. Runs full pre-submission audit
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


def main():
    print("=" * 70)
    print("STARTING DUAL-MODEL ENSEMBLE GENERATION")
    print("=" * 70)

    ckpt1 = PROJECT_ROOT / "configs/checkpoints/best_Unet_resnet34.pth"
    ckpt2 = PROJECT_ROOT / "configs/checkpoints/best_UnetPlusPlus_resnet34.pth"

    if not ckpt1.exists():
        raise FileNotFoundError(f"Checkpoint 1 not found: {ckpt1}")
    if not ckpt2.exists():
        raise FileNotFoundError(f"Checkpoint 2 not found: {ckpt2}")

    output_csv = PROJECT_ROOT / "submissions/sub_v3_ensemble_unet_unetpp.csv"

    print(f"\n[Ensemble Models]")
    print(f"  1. {ckpt1.name}")
    print(f"  2. {ckpt2.name}")

    # Generate ensemble predictions
    run_ensemble_inference(
        test_csv_path=PROJECT_ROOT / "data/raw/Test.csv",
        img_dir=PROJECT_ROOT / "data/raw/images",
        checkpoint_paths=[ckpt1, ckpt2],
        output_csv_path=output_csv,
        batch_size=16,
        threshold=0.40,
        min_component_pixels=10,
        bridge_gaps=True,
        max_gap_px=6,
        simplify_tolerance=0.60,
        use_tta=True,
        weights=[0.45, 0.55]
    )

    # Stage for browser subagent
    ARTIFACT_UPLOADS.mkdir(parents=True, exist_ok=True)
    staged_dest = ARTIFACT_UPLOADS / output_csv.name
    shutil.copy2(output_csv, staged_dest)
    print(f"\n[Staging] Successfully staged for browser subagent at:\n  {staged_dest}")

    print("\n[Audit] Final verification:")
    verify_submission(output_csv, PROJECT_ROOT / "data/raw/Test.csv")
    print("\n[READY] File is verified and staged for automatic browser submission.")


if __name__ == "__main__":
    main()
