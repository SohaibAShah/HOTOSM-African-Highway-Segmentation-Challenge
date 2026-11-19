#!/usr/bin/env python3
"""
Automated data extractor for HOTOSM African Highway Segmentation Challenge.

Extracts HOTOSM_Train*.zip and HOTOSM_Test*.zip into data/raw/
stripping top-level 'zindi/' prefix so the layout is clean:
data/raw/
├── Train.csv
├── Test.csv
├── SampleSubmission.csv
├── VariableDefinitions.csv
├── HOTOSM_Starter_Notebook.ipynb
└── images/ (contains all 7,246 train + 4,548 test PNGs)
    ├── ID_000001.png
    └── ...
"""

import os
import sys
import glob
import zipfile
from pathlib import Path

BASE_DIR = Path("/home/syed/PhD/Zindigi_HOTSOM")
DATA_RAW = BASE_DIR / "data/raw"

def clean_zone_identifiers():
    """Remove Windows Zone.Identifier metadata files."""
    for root, _, files in os.walk(BASE_DIR):
        for f in files:
            if ":Zone.Identifier" in f:
                try:
                    os.remove(os.path.join(root, f))
                except Exception:
                    pass

def find_zip(pattern: str):
    matches = list(BASE_DIR.glob(pattern)) + list(DATA_RAW.glob(pattern))
    return matches[0] if matches else None

def extract_zip(zip_path: Path, dest_dir: Path):
    print(f"[Extract] Extracting {zip_path.name} ({zip_path.stat().st_size / (1024*1024):.1f} MB)...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        for member in z.infolist():
            # strip 'zindi/' prefix
            rel_path = member.filename
            if rel_path.startswith("zindi/"):
                rel_path = rel_path[len("zindi/"):]
            if not rel_path:
                continue
            target_path = dest_dir / rel_path
            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as source, open(target_path, "wb") as target:
                    target.write(source.read())
    print(f"[Extract] Completed {zip_path.name}.")

def main():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    clean_zone_identifiers()

    train_zip = find_zip("HOTOSM_Train*.zip")
    test_zip = find_zip("HOTOSM_Test*.zip")

    if not train_zip or not test_zip:
        print(f"[ERROR] Could not find both train and test archives. Train: {train_zip}, Test: {test_zip}")
        sys.exit(1)

    extract_zip(train_zip, DATA_RAW)
    extract_zip(test_zip, DATA_RAW)

    # Create convenience symlinks train/ -> images/ and test/ -> images/
    train_link = DATA_RAW / "train"
    test_link = DATA_RAW / "test"
    images_dir = DATA_RAW / "images"

    if images_dir.exists():
        if not train_link.exists():
            os.symlink("images", train_link)
        if not test_link.exists():
            os.symlink("images", test_link)

    # Copy starter notebook to notebooks/
    starter_src = DATA_RAW / "HOTOSM_Starter_Notebook.ipynb"
    if starter_src.exists():
        starter_dst = BASE_DIR / "notebooks/HOTOSM_Starter_Notebook.ipynb"
        import shutil
        shutil.copy2(starter_src, starter_dst)
        print(f"[Setup] Copied starter notebook to {starter_dst}")

    # Summary
    print("\n" + "="*50)
    print("EXTRACTION SUMMARY:")
    for item in sorted(DATA_RAW.iterdir()):
        if item.is_dir() and not item.is_symlink():
            count = len(list(item.glob("*.png")))
            print(f"  - Directory: {item.name}/ ({count:,} PNG images)")
        elif item.is_symlink():
            print(f"  - Symlink:   {item.name} -> {os.readlink(item)}")
        else:
            print(f"  - File:      {item.name} ({item.stat().st_size / 1024:.1f} KiB)")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
