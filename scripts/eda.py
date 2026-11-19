#!/usr/bin/env python3
"""
Exploratory Data Analysis for HOTOSM African Highway Segmentation Challenge.
"""

from pathlib import Path
import pandas as pd
from PIL import Image

DATA_RAW = Path("/home/syed/PhD/Zindigi_HOTSOM/data/raw")

def main():
    train_df = pd.read_csv(DATA_RAW / "Train.csv")
    test_df = pd.read_csv(DATA_RAW / "Test.csv")

    print("==========================================")
    print("        HOTOSM CHALLENGE EDA REPORT        ")
    print("==========================================")

    print(f"\n1. DATASET VOLUMES:")
    print(f"   Train tiles: {len(train_df):,}")
    print(f"   Test tiles:  {len(test_df):,}")

    train_df['has_road'] = ~train_df['geometry'].str.contains('EMPTY', na=True)
    pos_count = train_df['has_road'].sum()
    empty_count = len(train_df) - pos_count
    print(f"\n2. ROAD PRESENCE IN TRAIN:")
    print(f"   Tiles WITH roads:    {pos_count:,} ({pos_count / len(train_df) * 100:.2f}%)")
    print(f"   Tiles WITHOUT roads: {empty_count:,} ({empty_count / len(train_df) * 100:.2f}%)")

    print(f"\n3. RESOLUTION / GROUND SAMPLING DISTANCE (metres_per_pixel):")
    print("   TRAIN:")
    for stat, val in train_df['metres_per_pixel'].describe().items():
        print(f"     {stat:8s}: {val:.4f}")
    print("   TEST:")
    for stat, val in test_df['metres_per_pixel'].describe().items():
        print(f"     {stat:8s}: {val:.4f}")

    # Inspect images
    img_dir = DATA_RAW / "images"
    sample_id = train_df.iloc[0]['ID']
    sample_path = img_dir / f"{sample_id}.png"
    if sample_path.exists():
        with Image.open(sample_path) as img:
            print(f"\n4. IMAGE TILE PROPERTIES:")
            print(f"   Resolution: {img.size[0]} x {img.size[1]} px")
            print(f"   Color Mode: {img.mode} (8-bit RGB)")

    print("\n==========================================")

if __name__ == "__main__":
    main()
