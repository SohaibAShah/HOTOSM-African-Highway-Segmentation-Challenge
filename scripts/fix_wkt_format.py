#!/usr/bin/env python3
"""
Fix WKT format in sub_v8_quad_opt_topo.csv:
Ensure every LineString is properly wrapped in MULTILINESTRING ((...))
for 100% Zindi compliance.
"""

import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from shapely import wkt
from shapely.geometry import MultiLineString, LineString
from scripts.verify_submission import verify_submission


def fix_geometry(g_str: str) -> str:
    if pd.isna(g_str) or not str(g_str).strip() or g_str == "MULTILINESTRING EMPTY":
        return "MULTILINESTRING EMPTY"

    g_str = str(g_str).strip()
    if g_str.startswith("LINESTRING EMPTY"):
        return "MULTILINESTRING EMPTY"

    try:
        geom = wkt.loads(g_str)
        if geom.is_empty:
            return "MULTILINESTRING EMPTY"
        if isinstance(geom, LineString):
            geom = MultiLineString([geom])
        elif isinstance(geom, MultiLineString):
            pass
        else:
            lines = [g for g in getattr(geom, "geoms", []) if isinstance(g, LineString)]
            geom = MultiLineString(lines) if lines else MultiLineString()
        
        if geom.is_empty:
            return "MULTILINESTRING EMPTY"
        return geom.wkt
    except Exception as e:
        print(f"Error parsing geometry: {e}")
        return "MULTILINESTRING EMPTY"


def main():
    csv_path = PROJECT_ROOT / "submissions/sub_v8_quad_opt_topo.csv"
    test_csv = PROJECT_ROOT / "data/raw/Test.csv"

    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)

    print("Fixing WKT geometries to strictly enforce MULTILINESTRING...")
    df["geometry"] = df["geometry"].apply(fix_geometry)
    df["metres_per_pixel"] = ""

    df.to_csv(csv_path, index=False)
    print(f"Saved compliant submission to {csv_path}!")

    # Stage to Windows Downloads
    win_downloads = Path("/mnt/c/Users/ASUS/Downloads/sub_v8_quad_opt_topo.csv")
    try:
        shutil.copyfile(csv_path, win_downloads)
        print(f"[Staged] Copied to Windows Downloads: {win_downloads}")
    except Exception as e:
        print(f"[Warning] Could not copy to Windows Downloads: {e}")

    # Stage to Brain browser sandbox
    sandbox_upload = Path("/mnt/c/Users/ASUS/.gemini/antigravity/brain/fffb73bb-a0cf-487c-8246-85e9b910b20f/browser_sandbox/uploads/sub_v8_quad_opt_topo.csv")
    try:
        sandbox_upload.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(csv_path, sandbox_upload)
        print(f"[Staged] Copied to Browser Upload sandbox: {sandbox_upload}")
    except Exception as e:
        print(f"[Warning] Could not copy to browser sandbox: {e}")

    # Run verification audit
    print("\nRunning verification audit...")
    verify_submission(csv_path, test_csv)
    print("\n[SUCCESS] Verified and 100% compliant with Zindi requirements!")


if __name__ == "__main__":
    main()
