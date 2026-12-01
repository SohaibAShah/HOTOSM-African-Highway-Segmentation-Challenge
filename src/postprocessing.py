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

def extend_to_border(lines, width: int = 256, height: int = 256, max_extend_px: float = 8.0,
                     direction_px: float = 6.0):
    """
    Ground-truth centrelines are clipped to the tile, so ~73% of GT line ends lie exactly on the
    border. Thinning stops predicted lines a few pixels short. For every dangling endpoint
    (not shared with another line) that is within `max_extend_px` of the border, extend the
    line to the border: along its own heading when that reaches the border within the limit,
    otherwise straight to the nearest border.
    """
    if max_extend_px <= 0 or not lines:
        return lines
    ends = [(round(x, 3), round(y, 3)) for ln in lines for x, y in (ln.coords[0], ln.coords[-1])]
    counts = {}
    for p in ends:
        counts[p] = counts.get(p, 0) + 1
    interior = {(round(x, 3), round(y, 3)) for ln in lines for x, y in list(ln.coords)[1:-1]}

    def border_point(p, q):
        x, y = p
        dist_edge = min(x, y, width - x, height - y)
        if dist_edge > max_extend_px or dist_edge <= 1e-6:
            return None
        dx, dy = x - q[0], y - q[1]
        norm = np.hypot(dx, dy)
        if norm > 1e-6:
            dx, dy = dx / norm, dy / norm
            ts = []
            if dx > 1e-6: ts.append((width - x) / dx)
            if dx < -1e-6: ts.append(-x / dx)
            if dy > 1e-6: ts.append((height - y) / dy)
            if dy < -1e-6: ts.append(-y / dy)
            if ts:
                t = min(ts)
                if t <= max_extend_px:
                    return (float(np.clip(x + t * dx, 0, width)), float(np.clip(y + t * dy, 0, height)))
        # fallback: perpendicular to the nearest border
        k = int(np.argmin([x, y, width - x, height - y]))
        return [(0.0, y), (x, 0.0), (float(width), y), (x, float(height))][k]

    out = []
    for ln in lines:
        coords = list(ln.coords)
        L = ln.length
        for at_start in (True, False):
            p = coords[0] if at_start else coords[-1]
            key = (round(p[0], 3), round(p[1], 3))
            if counts.get(key, 0) > 1 or key in interior:
                continue  # junction, not a dangling end
            q = ln.interpolate(min(direction_px, L) if at_start else max(L - direction_px, 0)).coords[0]
            b = border_point(p, q)
            if b is None:
                continue
            coords = [b] + coords if at_start else coords + [b]
        out.append(LineString(coords))
    return out


def hysteresis_mask(prob_map: np.ndarray, high: float, low: float) -> np.ndarray:
    """Pixels >= `low` whose 8-connected region contains a pixel >= `high`, as a 0/1 float map."""
    regions, _ = label(prob_map >= low, structure=np.ones((3, 3)))
    seeded = np.unique(regions[prob_map >= high])
    return np.isin(regions, seeded[seeded > 0]).astype(np.float32)


def mask_to_wkt_scaled(prob_map: np.ndarray, out_size: int = 256, **cfg) -> str:
    """
    Vectorise a probability map stored at a larger size (e.g. 384 px) without downsampling it,
    then scale the line coordinates back to the `out_size` tile grid.
    Pixel-length parameters are scaled by the same factor so they mean the same ground distance.
    """
    h, w = prob_map.shape
    s = w / out_size
    if abs(s - 1.0) < 1e-6:
        return mask_to_wkt_multilinestring(prob_map, width=out_size, height=out_size, **cfg)
    cfg = dict(cfg)
    for key in ("min_component_pixels", "max_gap_px"):
        if key in cfg:
            cfg[key] = int(round(cfg[key] * s))
    for key in ("simplify_tolerance", "border_extend_px"):
        if key in cfg:
            cfg[key] = cfg[key] * s
    cfg.pop("width", None)
    cfg.pop("height", None)
    big = mask_to_wkt_multilinestring(prob_map, width=w, height=h, **cfg)
    if big == "MULTILINESTRING EMPTY":
        return big
    from shapely import from_wkt
    from shapely.affinity import scale as affine_scale
    from shapely.geometry import box
    geom = affine_scale(from_wkt(big), xfact=1 / s, yfact=1 / s, origin=(0, 0))
    geom = geom.intersection(box(0, 0, out_size, out_size))
    lines = [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, LineString) and g.length > 0]
    if not lines:
        return "MULTILINESTRING EMPTY"
    return to_wkt(MultiLineString(lines), rounding_precision=3)


def mask_to_wkt_multilinestring(
    prob_map: np.ndarray,
    threshold: float = 0.40,
    width: int = 256,
    height: int = 256,
    min_component_pixels: int = 12,
    simplify_tolerance: float = 0.60,
    max_vertices: int = 4096,
    bridge_gaps: bool = False,
    max_gap_px: int = 4,
    border_extend_px: float = 0.0,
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

    lines = extend_to_border(lines, width=width, height=height, max_extend_px=border_extend_px)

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
