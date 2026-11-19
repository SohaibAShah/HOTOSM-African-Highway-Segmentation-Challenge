"""
Topology-preserving post-processing pipeline for road segmentation masks.
Incorporates the official Zhang-Suen thinning and graph-walk path tracing from the HOTOSM benchmark,
enhanced with optional endpoint gap-bridging and vertex bounding.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import cKDTree
import cv2
from shapely.geometry import LineString, MultiLineString
from shapely import to_wkt

def thin_mask(binary: np.ndarray) -> np.ndarray:
    """Thin a padded binary mask with the Zhang-Suen algorithm (official HOTOSM reference)."""
    mask = (binary > 0).astype(np.uint8)
    center = mask[1:-1, 1:-1]
    neighbors = (
        mask[:-2, 1:-1], mask[:-2, 2:], mask[1:-1, 2:], mask[2:, 2:],
        mask[2:, 1:-1], mask[2:, :-2], mask[1:-1, :-2], mask[:-2, :-2]
    )
    north, _, east, _, south, _, west, _ = neighbors
    while True:
        changed = False
        for a, b, c, d in ((north, east, south, west), (east, north, west, south)):
            count = sum(neighbors)
            transitions = sum(
                (n == 0).astype(np.uint8) & following
                for n, following in zip(neighbors, neighbors[1:] + neighbors[:1])
            )
            delete = (
                (center != 0) & (count >= 2) & (count <= 6) & (transitions == 1)
                & (a * b * c == 0) & (b * c * d == 0)
            )
            changed |= bool(delete.any())
            center[delete] = 0
        if not changed:
            return mask * 255

def extract_paths(skeleton: np.ndarray):
    """Walk each skeleton edge once, including junctions and closed loops."""
    pixels = {tuple(p) for p in np.argwhere(skeleton)}
    graph = {}
    for row, col in sorted(pixels):
        adjacent = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            other = row + dy, col + dx
            if other in pixels and not (dy and dx and ((row + dy, col) in pixels or (row, col + dx) in pixels)):
                adjacent.append(other)
        graph[row, col] = adjacent

    used = set()
    for node in sorted(graph, key=lambda item: (len(graph[item]) == 2, item)):
        for neighbour in graph[node]:
            edge = tuple(sorted((node, neighbour)))
            if edge in used:
                continue
            result = [node, neighbour]
            used.add(edge)
            while len(graph[result[-1]]) == 2:
                a, b = graph[result[-1]]
                following = b if a == result[-2] else a
                edge = tuple(sorted((result[-1], following)))
                if edge in used:
                    break
                used.add(edge)
                result.append(following)
            yield result

def bridge_endpoints(skeleton: np.ndarray, max_gap_px: int = 4) -> np.ndarray:
    """Connect terminal endpoints to bridge shadow/tree canopy breaks in road networks."""
    if skeleton.sum() == 0:
        return skeleton
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    filtered = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel)
    ey, ex = np.where(filtered == 11)
    if len(ex) < 2:
        return skeleton
    endpoints = np.column_stack((ex, ey))
    tree = cKDTree(endpoints)
    pairs = tree.query_pairs(r=max_gap_px)
    out = skeleton.copy()
    for i, j in pairs:
        pt1 = tuple(endpoints[i])
        pt2 = tuple(endpoints[j])
        cv2.line(out, pt1, pt2, color=1, thickness=1)
    return (out > 0).astype(np.uint8)

def mask_to_wkt_multilinestring(
    prob_map: np.ndarray,
    threshold: float = 0.40,
    width: int = 256,
    height: int = 256,
    min_component_pixels: int = 12,
    simplify_tolerance: float = 0.60,
    max_vertices: int = 4096,
    bridge_gaps: bool = False,
    max_gap_px: int = 4
) -> str:
    """
    Transforms probability map into compliant WKT MULTILINESTRING.
    Uses the official HOTOSM path walking + simplification + vertex bounding.
    """
    if prob_map is None or prob_map.size == 0:
        return "MULTILINESTRING EMPTY"

    # Resize probability map to native tile size if needed
    if prob_map.shape != (height, width):
        prob_img = Image.fromarray(prob_map.astype(np.float32)).resize(
            (width, height), Image.Resampling.BILINEAR
        )
        resized_prob = np.asarray(prob_img)
    else:
        resized_prob = prob_map

    # Threshold
    binary = resized_prob >= threshold
    if not binary.any():
        return "MULTILINESTRING EMPTY"

    # Thinning
    skeleton = thin_mask(np.pad(binary, 1))[1:-1, 1:-1] > 0
    if not skeleton.any():
        return "MULTILINESTRING EMPTY"

    if bridge_gaps:
        skeleton = bridge_endpoints(skeleton.astype(np.uint8), max_gap_px=max_gap_px) > 0

    # Filter small noise components
    components, _ = label(skeleton, structure=np.ones((3, 3), dtype=bool))
    counts = np.bincount(components.ravel())
    keep = counts >= min_component_pixels
    keep[0] = False

    cleaned_skeleton = keep[components]
    if not cleaned_skeleton.any():
        return "MULTILINESTRING EMPTY"

    # Extract polylines
    lines = []
    for trace in extract_paths(cleaned_skeleton):
        line = LineString([(col + 0.5, row + 0.5) for row, col in trace])
        if simplify_tolerance > 0:
            line = line.simplify(simplify_tolerance)
        if line.length > 0:
            lines.append(line)

    if not lines:
        return "MULTILINESTRING EMPTY"

    # Vertex limiter
    total_vertices = sum(len(line.coords) for line in lines)
    if total_vertices > max_vertices:
        kept, remaining = [], max_vertices
        for line in sorted(lines, key=lambda l: l.length, reverse=True):
            v_count = len(line.coords)
            if v_count <= remaining:
                kept.append(line)
                remaining -= v_count
        lines = kept

    if not lines:
        return "MULTILINESTRING EMPTY"

    mls = MultiLineString(lines)
    return to_wkt(mls, rounding_precision=3)
