#!/usr/bin/env python3
"""
8-fold (flips + transposes) test-time augmentation, with and without reflect border padding.

Reuses the cached 4-flip maps (val_probs_<name>.npz) and writes
  val_probs_<name>_d4.npz     8-fold, no padding
  val_probs_<name>_d4pad.npz  8-fold on tiles reflect-padded by --pad px, then cropped back

Example:
  python scripts/cache_tta8.py --name h --checkpoint configs/checkpoints/<model>.pth
  (test tiles: --name test_h --csv data/raw/Test.csv)
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.cache_val_probs import get_val_df
from scripts.generate_ensemble_submission import load_model
from src.dataset import HighwayDataset, get_valid_transforms

FLIPS = [(), (3,), (2,), (2, 3)]


def flip(x, dims):
    return torch.flip(x, dims) if dims else x


def predict(model, images, transpose, device):
    """Sum of probabilities over the 4 flips, optionally of the transposed tile."""
    total = 0
    for dims in FLIPS:
        x = flip(images, dims)
        if transpose:
            x = x.transpose(2, 3)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            p = torch.sigmoid(model(x)).float()
        if transpose:
            p = p.transpose(2, 3)
        total = total + flip(p, dims)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--pad", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--memory-fraction", type=float, default=0.3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    model = load_model(Path(args.checkpoint), device)
    out = PROJECT_ROOT / "data/processed"
    cached = np.load(out / f"val_probs_{args.name}.npz")
    flips4 = cached["probs"].astype(np.float32)

    df = pd.read_csv(args.csv) if args.csv else get_val_df(PROJECT_ROOT / "data/raw/Train.csv")
    ds = HighwayDataset(df, PROJECT_ROOT / "data/raw/images", transforms=get_valid_transforms(), is_test=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    ids, d4, padded = [], [], []
    pad = args.pad
    done = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"tta8 {args.name}"):
            images = batch["image"].to(device)
            n = images.size(0)
            transposed = predict(model, images, True, device).squeeze(1).cpu().numpy() / 4
            d4.append(((flips4[done:done + n] + transposed) / 2).astype(np.float16))
            big = F.pad(images, (pad,) * 4, mode="reflect")
            p = (predict(model, big, False, device) + predict(model, big, True, device)) / 8
            padded.append(p[:, 0, pad:-pad, pad:-pad].cpu().numpy().astype(np.float16))
            ids.extend(batch["ID"])
            done += n

    assert (np.array(ids) == cached["ids"].astype(str)).all(), "tile order differs from the cached maps"
    for suffix, maps in (("d4", d4), ("d4pad", padded)):
        np.savez_compressed(out / f"val_probs_{args.name}_{suffix}.npz", ids=np.array(ids), probs=np.concatenate(maps))
        print(f"Saved val_probs_{args.name}_{suffix}.npz")


if __name__ == "__main__":
    main()
