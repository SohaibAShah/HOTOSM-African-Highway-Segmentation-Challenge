"""
Utility functions for geometry parsing, rasterization, vectorization, and submission exporting.
"""

from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import MultiLineString, LineString, GeometryCollection
import cv2
from skimage.morphology import skeletonize

def parse_wkt_geometry(geom_str: str) -> MultiLineString:
    """Parse WKT string safely into a Shapely MultiLineString."""
    if pd.isna(geom_str) or not str(geom_str).strip():
        return MultiLineString()
    
    geom_str = str(geom_str).strip()
    if geom_str == "MULTILINESTRING EMPTY":
        return MultiLineString()
        
    try:
        geom = wkt.loads(geom_str)
        if geom.is_empty:
            return MultiLineString()
        if isinstance(geom, MultiLineString):
            return geom
        elif isinstance(geom, LineString):
            return MultiLineString([geom])
        elif isinstance(geom, GeometryCollection):
            lines = [g for g in geom.geoms if isinstance(g, LineString)]
            return MultiLineString(lines) if lines else MultiLineString()
    except Exception:
        pass
    return MultiLineString()

def geometry_to_wkt(geom: MultiLineString) -> str:
    """Convert Shapely geometry to compliant WKT string for Zindi."""
    if geom is None or geom.is_empty:
        return "MULTILINESTRING EMPTY"
    
    if isinstance(geom, LineString):
        geom = MultiLineString([geom])
    elif not isinstance(geom, MultiLineString):
        lines = [g for g in getattr(geom, "geoms", []) if isinstance(g, LineString)]
        if not lines:
            return "MULTILINESTRING EMPTY"
        geom = MultiLineString(lines)

    return geom.wkt

def wkt_to_raster_mask(geom_str: str, height: int = 256, width: int = 256, line_thickness: int = 1) -> np.ndarray:
    """
    Rasterize WKT MultiLineString onto a 2D numpy binary mask (0 or 255).
    Pixel coordinates: (0, 0) is top-left corner.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    geom = parse_wkt_geometry(geom_str)
    if geom.is_empty:
        return mask

    for line in geom.geoms:
        coords = np.array(line.coords, dtype=np.int32)
        if len(coords) < 2:
            continue
        # cv2.polylines expects points as (x, y)
        cv2.polylines(mask, [coords], isClosed=False, color=255, thickness=line_thickness)

    return mask

def binary_mask_to_multilinestring(mask: np.ndarray, min_length: float = 3.0, simplify_tolerance: float = 0.5) -> MultiLineString:
    """
    Convert a 2D binary segmentation mask into a vectorized MultiLineString:
    1. Skeletonize to 1-pixel width centreline.
    2. Extract line segments via contour tracing or graph paths.
    3. Filter out micro-noise and simplify lines with Douglas-Peucker.
    """
    if mask.max() == 0:
        return MultiLineString()

    # Ensure binary 0/1
    binary = (mask > 0).astype(np.uint8)
    skeleton = skeletonize(binary).astype(np.uint8)

    if skeleton.sum() == 0:
        return MultiLineString()

    # Find contours along the skeleton
    contours, _ = cv2.findContours(skeleton, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    lines = []

    for cnt in contours:
        # cnt shape: (N, 1, 2)
        pts = cnt.reshape(-1, 2)
        if len(pts) >= 2:
            # Check length
            diffs = np.diff(pts, axis=0)
            length = np.sum(np.sqrt((diffs ** 2).sum(axis=1)))
            if length >= min_length:
                ls = LineString(pts)
                if simplify_tolerance > 0:
                    ls = ls.simplify(simplify_tolerance, preserve_topology=True)
                if isinstance(ls, LineString) and len(ls.coords) >= 2:
                    lines.append(ls)

    if not lines:
        return MultiLineString()

    return MultiLineString(lines)

def export_submission(df: pd.DataFrame, output_path: Path, copy_to_windows_downloads: bool = True) -> Path:
    """
    Export submission CSV in strict Zindi format:
    Columns: ID,geometry,metres_per_pixel (metres_per_pixel empty)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure correct columns and empty metres_per_pixel
    df_out = pd.DataFrame()
    df_out["ID"] = df["ID"]
    df_out["geometry"] = df["geometry"]
    df_out["metres_per_pixel"] = ""

    # Save to CSV
    df_out.to_csv(output_path, index=False)
    print(f"[Export] Saved submission to: {output_path}")

    # Copy to Windows Downloads for fast manual upload
    if copy_to_windows_downloads:
        win_downloads = Path("/mnt/c/Users/ASUS/Downloads")
        if win_downloads.exists():
            win_dest = win_downloads / output_path.name
            shutil.copy2(output_path, win_dest)
            print(f"[Export] Copied to Windows Downloads: {win_dest}")

    return output_path
