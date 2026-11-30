#!/usr/bin/env python3
"""
Submission v8: Topology-Preserving Quad-Model Ensemble (v8)
Combines our 4 strongest 10-epoch models:
1. U-Net++ (ResNet34)    - weight 0.40 | Val F1: 0.5093
2. FPN (ResNet34)        - weight 0.25 | Val F1: 0.5076
3. DeepLabV3+ (ResNet34) - weight 0.25 | Val F1: 0.5038
4. U-Net (ResNet34)      - weight 0.10 | Val F1: 0.4837

Key Innovations:
- 4-fold geometric Test-Time Augmentation (TTA)
- Calibrated probability threshold: 0.32
- Endpoint-to-Endpoint topological gap bridging (10px)
- T-Junction dead-end edge snapping (10px) to directly boost TOPO F1 & APLS
- Short whisker/spur pruning (<3px) to remove false topological dead-ends
- Douglas-Peucker simplification (0.60px)
"""

import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm

from src.models import RoadSegmentationModel
from scripts.test_advanced_postproc import mask_to_wkt_advanced
from scripts.verify_submission import verify_submission


class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        tile_id = str(row["ID"])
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
    print("=" * 75)
    print("STARTING TOPOLOGY-PRESERVING QUAD ENSEMBLE (v8)")
    print("Architectures: U-Net++ (0.40) + FPN (0.25) + DeepLabV3+ (0.25) + U-Net (0.10)")
    print("Features: 4-fold TTA + T-Junction Snapping + Spur Pruning + th=0.32")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    ckpts = [
        {"path": PROJECT_ROOT / "configs/checkpoints/best_UnetPlusPlus_resnet34.pth", "weight": 0.40},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_FPN_resnet34.pth",          "weight": 0.25},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth", "weight": 0.25},
        {"path": PROJECT_ROOT / "configs/checkpoints/best_Unet_resnet34.pth",          "weight": 0.10},
    ]

    models = []
    weights = []
    for cfg in ckpts:
        cp_path = cfg["path"]
        if not cp_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cp_path}")
        sd = torch.load(cp_path, map_location=device)
        model = RoadSegmentationModel(arch=sd["arch"], encoder_name=sd["encoder"]).to(device)
        model.load_state_dict(sd["model_state_dict"])
        model.eval()
        models.append(model)
        weights.append(cfg["weight"])
        print(f"  Loaded {sd['arch']}+{sd['encoder']} (epoch {sd.get('epoch', '?')}, score {sd.get('best_score', '?'):.4f}) | Weight: {cfg['weight']}")

    print(f"[Weights] Normalized weights: {weights} (sum={sum(weights):.2f})")

    # Load test data
    test_csv = PROJECT_ROOT / "data/raw/Test.csv"
    img_dir = PROJECT_ROOT / "data/raw/images"
    test_df = pd.read_csv(test_csv)
    print(f"[Test Data] {len(test_df):,} test tiles")

    test_ds = TestDataset(test_df, img_dir)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    records = []
    pbar = tqdm(test_loader, desc="Quad TTA + Topo Inference", dynamic_ncols=True)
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

                wkt = mask_to_wkt_advanced(
                    p_map,
                    threshold=0.32,
                    min_component_pixels=15,
                    max_gap_px=10,
                    min_spur_len=3,
                    simplify_tolerance=0.60
                )

                records.append({
                    "ID": t_id,
                    "geometry": wkt,
                    "metres_per_pixel": ""
                })

    sub_df = pd.DataFrame(records)
    sub_df = sub_df[["ID", "geometry", "metres_per_pixel"]]

    out_path = PROJECT_ROOT / "submissions/sub_v8_quad_opt_topo.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False)
    print(f"\n[Saved] Submission saved: {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # Stage to Windows Downloads
    win_downloads = Path("/mnt/c/Users/ASUS/Downloads/sub_v8_quad_opt_topo.csv")
    try:
        shutil.copyfile(out_path, win_downloads)
        print(f"[Staged] Copied to Windows Downloads: {win_downloads}")
    except Exception as e:
        print(f"[Warning] Could not copy to Windows Downloads: {e}")

    # Stage to Brain browser sandbox
    sandbox_upload = Path("/mnt/c/Users/ASUS/.gemini/antigravity/brain/fffb73bb-a0cf-487c-8246-85e9b910b20f/browser_sandbox/uploads/sub_v8_quad_opt_topo.csv")
    try:
        sandbox_upload.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_path, sandbox_upload)
        print(f"[Staged] Copied to Browser Upload sandbox: {sandbox_upload}")
    except Exception as e:
        print(f"[Warning] Could not copy to browser sandbox: {e}")

    # Run verification audit
    verify_submission(out_path, test_csv)
    print("\n[SUCCESS] Submission v8 is verified and ready for upload!")


if __name__ == "__main__":
    main()
