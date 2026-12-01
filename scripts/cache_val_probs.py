#!/usr/bin/env python3
"""
Cache ensemble probability maps for the held-out validation split so that
post-processing can be tuned offline against the full local score.

Uses the same split as scripts/train.py (stratified on has_road, test_size=0.15, seed=42),
so the checkpoints never saw these tiles during training.

Output: data/processed/val_probs_<name>.npz with keys ids (str), probs (float16, N x 256 x 256).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.dataset import HighwayDataset, get_valid_transforms
from scripts.generate_ensemble_submission import load_model, tta_predict_single_model


def get_val_df(train_csv: Path, val_split: float = 0.15, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(train_csv)
    df["has_road"] = ~df["geometry"].str.contains("EMPTY", na=True)
    _, val_df = train_test_split(df, test_size=val_split, stratify=df["has_road"], random_state=seed)
    return val_df.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--weights", nargs="+", type=float, default=None)
    p.add_argument("--name", required=True)
    p.add_argument("--csv", default=None, help="Predict this CSV instead of the val split (e.g. data/raw/Test.csv)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out-size", type=int, default=None,
                   help="Store maps at this size (e.g. 384): models with input_scale return their native "
                        "logits, others are bilinearly upsampled. Default: tile size.")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_model(Path(c), device) for c in args.checkpoints]
    if args.out_size:
        for m in models:
            m.return_native = True
    w = args.weights or [1.0] * len(models)
    w = [x / sum(w) for x in w]

    if args.csv:
        df = pd.read_csv(args.csv)
        ds = HighwayDataset(df, PROJECT_ROOT / "data/raw/images", transforms=get_valid_transforms(), is_test=True)
    else:
        df = get_val_df(PROJECT_ROOT / "data/raw/Train.csv")
        ds = HighwayDataset(df, PROJECT_ROOT / "data/raw/images", transforms=get_valid_transforms(), is_test=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    ids, probs = [], []
    for batch in tqdm(loader, desc=f"cache {args.name}"):
        images = batch["image"].to(device)
        size = (args.out_size, args.out_size) if args.out_size else tuple(images.shape[-2:])
        acc = torch.zeros(images.size(0), 1, *size, device=device)
        for m, wi in zip(models, w):
            pm = tta_predict_single_model(m, images, device).float()
            if pm.shape[-2:] != size:
                pm = torch.nn.functional.interpolate(pm, size=size, mode="bilinear", align_corners=False)
            acc += wi * pm
        probs.append(acc.squeeze(1).float().cpu().numpy().astype(np.float16))
        ids.extend(batch["ID"])

    out = PROJECT_ROOT / f"data/processed/val_probs_{args.name}.npz"
    np.savez_compressed(out, ids=np.array(ids), probs=np.concatenate(probs))
    print(f"Saved {len(ids)} maps -> {out}")


if __name__ == "__main__":
    main()
