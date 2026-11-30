#!/usr/bin/env python3
"""
Hexa-Model Multi-Backbone Ensemble (v8) for HOTOSM African Highway Segmentation.
Blends:
1. U-Net++ (resnet34)      - Dense nested skip connections
2. FPN (resnet34)          - Multi-scale feature pyramid
3. DeepLabV3+ (resnet34)   - Atrous Spatial Pyramid Pooling (ASPP)
4. SegFormer (mit_b2)      - 27.5M parameter Hierarchical Vision Transformer
5. U-Net (resnet34)        - Symmetric baseline

Includes 4-fold Test-Time Augmentation (TTA), threshold calibration,
and topological gap bridging.
"""

import sys
import shutil
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm

from src.models import RoadSegmentationModel
from src.postprocessing import mask_to_wkt_multilinestring


class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tile_id = row["ID"]
        img_path = self.img_dir / f"{tile_id}.png"
        img = Image.open(img_path).convert("RGB")
        img_np = np.array(img, dtype=np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_img = (img_np - mean) / std
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1))

        return {
            "ID": tile_id,
            "image": tensor
        }


def predict_with_tta(model, images, device):
    """4-fold geometric TTA: identity, hflip, vflip, rot180."""
    t1 = images
    t2 = torch.flip(images, dims=[3])
    t3 = torch.flip(images, dims=[2])
    t4 = torch.rot90(images, k=2, dims=[2, 3])

    with torch.no_grad():
        with torch.amp.autocast("cuda"):
            p1 = torch.sigmoid(model(t1))
            p2 = torch.flip(torch.sigmoid(model(t2)), dims=[3])
            p3 = torch.flip(torch.sigmoid(model(t3)), dims=[2])
            p4 = torch.rot90(torch.sigmoid(model(t4)), k=-2, dims=[2, 3])

    return (p1 + p2 + p3 + p4) / 4.0


def main():
    print("=" * 70)
    print("STARTING HEXA-MODEL ENSEMBLE GENERATION (CNN + VISION TRANSFORMER B2)")
    print("Architectures: U-Net++ + FPN + DeepLabV3+ + SegFormer(mit_b2) + U-Net")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    # Model checkpoints & configurations
    ckpt_configs = [
        {"path": PROJECT_ROOT / "configs/checkpoints/best_UnetPlusPlus_resnet34.pth", "weight": 0.25},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_FPN_resnet34.pth",          "weight": 0.25},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth", "weight": 0.20},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_Unet_mit_b2.pth",            "weight": 0.25},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_Unet_resnet34.pth",          "weight": 0.05},
    ]

    print("\n[Models] Loading model ensemble...")
    models = []
    weights = []
    for cfg in ckpt_configs:
        cp_path = cfg["path"]
        if not cp_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cp_path}")
        sd = torch.load(cp_path, map_location=device)
        model = RoadSegmentationModel(arch=sd["arch"], encoder_name=sd["encoder"]).to(device)
        model.load_state_dict(sd["model_state_dict"])
        model.eval()
        models.append(model)
        weights.append(cfg["weight"])
        print(f"  Loaded {sd['arch']}+{sd['encoder']} (epoch {sd.get('epoch', '?')}, score {sd.get('best_score', '?')}) | Weight: {cfg['weight']}")

    print(f"[Weights] Normalized weights: {weights} (sum={sum(weights):.2f})")

    # Load test data
    test_csv = PROJECT_ROOT / "data/raw/Test.csv"
    img_dir = PROJECT_ROOT / "data/raw/images"
    test_df = pd.read_csv(test_csv)
    print(f"[Test Data] {len(test_df):,} test tiles")

    test_ds = TestDataset(test_df, img_dir)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    # Post-processing hyperparameters
    threshold = 0.32
    max_gap_px = 10
    min_component_pixels = 10
    print(f"[PostProc] th={threshold}, max_gap_px={max_gap_px}, min_component_pixels={min_component_pixels}")

    records = []
    pbar = tqdm(test_loader, desc="Hexa-Ensemble Inference", dynamic_ncols=True)
    with torch.no_grad():
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            tile_ids = batch["ID"]

            ensemble_prob = torch.zeros(images.size(0), 1, images.size(2), images.size(3), device=device)
            for model, w in zip(models, weights):
                prob = predict_with_tta(model, images, device)
                ensemble_prob += w * prob

            prob_np = ensemble_prob.squeeze(1).cpu().numpy()

            for i in range(len(tile_ids)):
                t_id = tile_ids[i]
                p_map = prob_np[i]

                wkt = mask_to_wkt_multilinestring(
                    p_map,
                    threshold=threshold,
                    bridge_gaps=True,
                    max_gap_px=max_gap_px,
                    min_component_pixels=min_component_pixels
                )

                records.append({
                    "ID": t_id,
                    "geometry": wkt,
                    "metres_per_pixel": ""
                })

    sub_df = pd.DataFrame(records)
    sub_df = sub_df[["ID", "geometry", "metres_per_pixel"]]

    out_path = PROJECT_ROOT / "submissions/sub_v8_hexa_ensemble.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False)
    print(f"\n[Saved] Submission saved: {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # Stage to Windows Downloads
    win_downloads = Path("/mnt/c/Users/ASUS/Downloads/sub_v8_hexa_ensemble.csv")
    try:
        shutil.copyfile(out_path, win_downloads)
        print(f"[Staged] Copied to Windows Downloads: {win_downloads}")
    except Exception as e:
        print(f"[Warning] Could not copy to Windows Downloads: {e}")

    # Stage to Brain browser sandbox
    sandbox_upload = Path("/mnt/c/Users/ASUS/.gemini/antigravity/brain/fffb73bb-a0cf-487c-8246-85e9b910b20f/browser_sandbox/uploads/sub_v8_hexa_ensemble.csv")
    try:
        sandbox_upload.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_path, sandbox_upload)
        print(f"[Staged] Copied to Browser Upload sandbox: {sandbox_upload}")
    except Exception as e:
        print(f"[Warning] Could not copy to browser sandbox: {e}")

    # Run verification audit
    import subprocess
    verify_script = PROJECT_ROOT / "scripts/verify_submission.py"
    subprocess.run([sys.executable, str(verify_script), str(out_path), str(test_csv)])

    print("\n[SUCCESS] Hexa-Model Ensemble ready: sub_v8_hexa_ensemble.csv")


if __name__ == "__main__":
    main()
