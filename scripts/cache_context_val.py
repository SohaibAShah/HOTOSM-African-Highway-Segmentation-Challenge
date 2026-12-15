#!/usr/bin/env python3
"""
VALIDATION-ONLY experiment: pad each tile with the real pixels of its neighbouring tiles
(data/processed/tile_neighbours.npz), reflect where there is no neighbour, run 8-fold TTA and crop.
Writes val_probs_<name>_d4ctx.npz. Not for test tiles: that use is unresolved with the organisers.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from scripts.cache_tta8 import predict
from scripts.cache_val_probs import get_val_df
from scripts.generate_ensemble_submission import load_model
from src.dataset import get_valid_transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pad", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    model = load_model(Path(args.checkpoint), device)

    table = np.load(PROJECT_ROOT / "data/processed/tile_neighbours.npz")
    ids = [str(i) for i in table["ids"]]
    right, down = table["right"], table["down"]
    left, up = np.full(len(ids), -1), np.full(len(ids), -1)
    for i, j in enumerate(right):
        if j >= 0:
            left[j] = i
    for i, j in enumerate(down):
        if j >= 0:
            up[j] = i
    where = {t: k for k, t in enumerate(ids)}

    def load(k):
        return np.asarray(Image.open(PROJECT_ROOT / f"data/raw/images/{ids[k]}.png").convert("RGB"))

    def step(k, table_):
        return -1 if k < 0 else table_[k]

    pad, size = args.pad, 256
    sides = {-1: (slice(0, pad), slice(size - pad, size)), 0: (slice(pad, pad + size), slice(0, size)),
             1: (slice(pad + size, None), slice(0, pad))}

    def padded(tile_id):
        k = where[tile_id]
        canvas = np.pad(load(k), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        vertical = {-1: up, 1: down}
        horizontal = {-1: left, 1: right}
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                n = k
                if dy:
                    n = step(n, vertical[dy])
                if dx:
                    n = step(n, horizontal[dx])
                if n < 0 and dy and dx:  # corner reached the other way round
                    n = step(step(k, horizontal[dx]), vertical[dy])
                if n >= 0:
                    (to_y, from_y), (to_x, from_x) = sides[dy], sides[dx]
                    canvas[to_y, to_x] = load(n)[from_y, from_x]
        return canvas

    val_ids = get_val_df(PROJECT_ROOT / "data/raw/Train.csv").ID.astype(str).tolist()
    transform = get_valid_transforms(size + 2 * pad)  # the default would resize back to 256
    out = []
    with torch.no_grad():
        for s in tqdm(range(0, len(val_ids), args.batch_size), desc=f"context {args.name}"):
            x = torch.stack([transform(image=padded(t))["image"] for t in val_ids[s:s + args.batch_size]]).to(device)
            assert x.shape[-1] == size + 2 * pad, x.shape
            p = (predict(model, x, False, device) + predict(model, x, True, device)) / 8
            assert p.shape[-1] == size + 2 * pad
            out.append(p[:, 0, pad:-pad, pad:-pad].cpu().numpy().astype(np.float16))
    path = PROJECT_ROOT / f"data/processed/val_probs_{args.name}_d4ctx.npz"
    np.savez_compressed(path, ids=np.array(val_ids), probs=np.concatenate(out))
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
