#!/usr/bin/env python3
"""
Pre-rasterize all Train.csv WKT strings to PNG masks (256x256, uint8).
This eliminates on-the-fly Shapely parsing in DataLoader workers,
speeding up epoch training time from ~16 mins to ~40 seconds!
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm
from src.utils import wkt_to_raster_mask

def main():
    train_csv = PROJECT_ROOT / "data/raw/Train.csv"
    masks_dir = PROJECT_ROOT / "data/processed/masks_thick5"
    masks_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_csv)
    print(f"Pre-rasterizing {len(df)} training masks (thickness=5) to {masks_dir}...")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Rasterizing masks"):
        tile_id = str(row["ID"])
        mask_path = masks_dir / f"{tile_id}.png"
        if mask_path.exists():
            continue
        geom_str = str(row.get("geometry", "MULTILINESTRING EMPTY"))
        # 256x256 mask, thickness=5, values 0 or 255
        mask = wkt_to_raster_mask(geom_str, height=256, width=256, line_thickness=5)
        cv2.imwrite(str(mask_path), mask)

    print(f"All {len(df)} masks saved successfully to {masks_dir}!")

if __name__ == "__main__":
    main()
