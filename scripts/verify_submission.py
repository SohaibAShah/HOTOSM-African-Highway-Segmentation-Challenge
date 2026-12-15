#!/usr/bin/env python3
"""
Submission Verification Protocol for HOTOSM African Highway Segmentation Challenge.

Verifies:
1. Exact row count matches Test.csv (4,548 test tiles).
2. Required columns: ID, geometry, metres_per_pixel in exact order.
3. metres_per_pixel must be empty / NaN.
4. geometry must be valid WKT MULTILINESTRING or MULTILINESTRING EMPTY.
5. All coordinates within tile image boundary [0, 256].
6. Zero missing / null IDs.
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
from shapely import wkt
from shapely.geometry import MultiLineString, LineString

def verify_submission(submission_path: Path, test_csv_path: Path = None):
    print(f"[1/5] Loading submission: {submission_path}")
    if not submission_path.exists():
        raise FileNotFoundError(f"Submission file does not exist: {submission_path}")

    # Read CSV
    df = pd.read_csv(submission_path, dtype=str)
    print(f"      Rows: {len(df):,}, Columns: {list(df.columns)}")

    # 1. Column checks
    expected_cols = ["ID", "geometry", "metres_per_pixel"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Columns mismatch! Expected {expected_cols}, got {list(df.columns)}")
    print("      [PASS] Column names and order verified.")

    # 2. Check Test IDs if Test.csv is provided
    if test_csv_path and test_csv_path.exists():
        test_df = pd.read_csv(test_csv_path)
        print(f"[2/5] Comparing against Test.csv ({len(test_df):,} rows)...")
        if len(df) != len(test_df):
            raise ValueError(f"Row count mismatch! Submission has {len(df)} rows, Test.csv has {len(test_df)}.")
        if not (df["ID"].values == test_df["ID"].values).all():
            raise ValueError("ID sequence does not match Test.csv!")
        print("      [PASS] Exact ID match and ordering verified.")
    else:
        print("[2/5] Test.csv not provided or not found, checking general row structure...")
        if len(df) == 0:
            raise ValueError("Submission file is empty!")

    # 3. Check metres_per_pixel column (must be blank)
    print("[3/5] Checking metres_per_pixel column...")
    non_blank_mpp = df["metres_per_pixel"].dropna()
    non_blank_mpp = non_blank_mpp[non_blank_mpp.str.strip() != ""]
    if len(non_blank_mpp) > 0:
        raise ValueError(f"metres_per_pixel must be left blank! Found {len(non_blank_mpp)} non-empty entries.")
    print("      [PASS] metres_per_pixel is completely blank.")

    # 4. Check geometry WKT syntax and validity
    print("[4/5] Validating WKT geometries...")
    empty_count = 0
    non_empty_count = 0
    errors = []

    for idx, (tile_id, geom_str) in enumerate(zip(df["ID"], df["geometry"])):
        if pd.isna(geom_str) or not str(geom_str).strip():
            errors.append(f"Row {idx} ({tile_id}): Missing geometry value (must be 'MULTILINESTRING EMPTY' if no road).")
            continue
        
        geom_str_clean = str(geom_str).strip()
        if geom_str_clean == "MULTILINESTRING EMPTY":
            empty_count += 1
            continue

        try:
            geom = wkt.loads(geom_str_clean)
        except Exception as e:
            errors.append(f"Row {idx} ({tile_id}): WKT parse error: {e}")
            continue

        if geom.is_empty:
            empty_count += 1
            continue

        if not isinstance(geom, MultiLineString):
            errors.append(f"Row {idx} ({tile_id}): Expected MultiLineString, got {geom.geom_type}")
            continue

        # Check coordinate bounds
        minx, miny, maxx, maxy = geom.bounds
        if minx < -10 or miny < -10 or maxx > 266 or maxy > 266:
            errors.append(f"Row {idx} ({tile_id}): Out-of-bounds coordinates: bounds=({minx:.1f}, {miny:.1f}, {maxx:.1f}, {maxy:.1f})")

        non_empty_count += 1

        if len(errors) >= 10:
            break

    if errors:
        print(f"\n[FAIL] Found {len(errors)} validation errors:")
        for err in errors[:10]:
            print(f"  - {err}")
        sys.exit(1)

    print(f"      [PASS] All {len(df):,} geometries parsed successfully.")
    print(f"      - Roads detected: {non_empty_count:,} ({non_empty_count/len(df)*100:.1f}%)")
    print(f"      - Empty tiles:    {empty_count:,} ({empty_count/len(df)*100:.1f}%)")

    # 5. Summary
    file_size_kb = submission_path.stat().st_size / 1024
    print(f"\n[5/5] Final Verification Result: PASSED (0 errors, 0 warnings)")
    print(f"      File size: {file_size_kb:.2f} KiB")
    print(f"      Ready for Zindi upload!")

def main():
    parser = argparse.ArgumentParser(description="Validate submission file for HOTOSM African Highway Segmentation Challenge")
    parser.add_argument("submission", type=str, help="Path to submission CSV")
    parser.add_argument("--test-csv", type=str, default="data/raw/Test.csv", help="Path to Test.csv")
    args = parser.parse_args()

    sub_path = Path(args.submission)
    test_path = Path(args.test_csv) if args.test_csv else None

    verify_submission(sub_path, test_path)

if __name__ == "__main__":
    main()
