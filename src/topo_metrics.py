"""
Local approximation of the full HOTOSM leaderboard score:
    0.5 * buffered centreline F1 (micro, 1 m)  +  0.3 * APLS  +  0.2 * TOPO F1

The official APLS / TOPO implementations are not published with the challenge, so these
are faithful re-implementations of the standard definitions on a per-tile basis:

* APLS (SpaceNet style): control nodes on each graph (endpoints, junctions and points every
  `ctrl_step_m` metres). Each control node is snapped to the other graph (within `snap_m`).
  For every pair of reference control nodes connected in the reference graph, the path length
  in the proposal graph is compared:  penalty = min(1, |L_ref - L_prop| / L_ref), missing → 1.
  APLS = harmonic mean of (gt→pred, pred→gt) directions.
* TOPO (Biagioni & Eriksson style): from every control node used as a seed, the network
  reachable within `radius_m` is sampled densely ("holes" on GT, "marbles" on prediction) and
  matched within `match_m`. Recall is accumulated from GT seeds, precision from predicted
  seeds (so spurious components are penalised). F1 per tile.

Tile-level conventions: GT empty & pred empty → 1.0, exactly one empty → 0.0.
Both APLS and TOPO are averaged over tiles. Absolute values will not match the
leaderboard exactly; use them to rank post-processing / model variants.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely import from_wkt

from src.metrics import compute_buffered_centreline_stats, compute_micro_buffered_f1

DENSE_STEP_PX = 2.0


class DenseGraph:
    """Road network sampled every ~2 px; nodes within 1 px of each other are joined."""

    def __init__(self, wkt: str, ctrl_step_px: float):
        geom = from_wkt(wkt) if isinstance(wkt, str) else wkt
        pts, edges, ctrl = [], [], []
        lines = [] if geom.is_empty else (list(geom.geoms) if hasattr(geom, "geoms") else [geom])
        for line in lines:
            if line.length <= 0:
                continue
            n = max(1, int(np.ceil(line.length / DENSE_STEP_PX)))
            d = np.linspace(0.0, line.length, n + 1)
            coords = np.array([line.interpolate(x).coords[0] for x in d])
            base = len(pts)
            pts.extend(coords)
            edges.extend((base + i, base + i + 1, d[i + 1] - d[i]) for i in range(n))
            # control nodes: both ends + every ctrl_step along the line
            marks = {0, n}
            for k in range(1, int(line.length // ctrl_step_px) + 1):
                marks.add(int(np.argmin(np.abs(d - k * ctrl_step_px))))
            ctrl.extend(base + m for m in marks)

        self.pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        self.n = len(self.pts)
        self.empty = self.n == 0
        if self.empty:
            return
        self.tree = cKDTree(self.pts)
        for i, j in self.tree.query_pairs(r=1.0):
            edges.append((i, j, float(np.hypot(*(self.pts[i] - self.pts[j]))) + 1e-6))
        e = np.asarray(edges, dtype=np.float64)
        w = np.maximum(e[:, 2], 1e-6)
        self.adj = coo_matrix((w, (e[:, 0].astype(int), e[:, 1].astype(int))), shape=(self.n, self.n)).tocsr()
        # de-duplicate control nodes that coincide (junctions shared by several lines)
        ctrl = np.array(sorted(set(ctrl)))
        keep, taken = [], cKDTree(self.pts[ctrl]) if len(ctrl) else None
        seen = set()
        for idx, c in enumerate(ctrl):
            if idx in seen:
                continue
            keep.append(c)
            seen.update(taken.query_ball_point(self.pts[c], r=1.0))
        self.ctrl = np.array(keep, dtype=int)

    def snap(self, xy: np.ndarray, max_px: float) -> np.ndarray:
        """Index of nearest node for each point, -1 if farther than max_px."""
        d, i = self.tree.query(xy, k=1)
        i = np.asarray(i)
        i[np.asarray(d) > max_px] = -1
        return i


def _apls_one_way(ref: DenseGraph, prop: DenseGraph, snap_px: float, min_path_px: float) -> float | None:
    c = ref.ctrl
    if len(c) < 2:
        return None
    proj = prop.snap(ref.pts[c], snap_px)
    d_ref = dijkstra(ref.adj, directed=False, indices=c)[:, c]
    valid_src = proj >= 0
    d_prop = np.full_like(d_ref, np.inf)
    if valid_src.any():
        dp = dijkstra(prop.adj, directed=False, indices=proj[valid_src])
        sub = np.full((valid_src.sum(), len(c)), np.inf)
        ok = proj >= 0
        sub[:, ok] = dp[:, proj[ok]]
        d_prop[valid_src] = sub
    iu = np.triu_indices(len(c), k=1)
    lr, lp = d_ref[iu], d_prop[iu]
    use = np.isfinite(lr) & (lr >= min_path_px)
    if not use.any():
        return None
    lr, lp = lr[use], lp[use]
    pen = np.where(np.isfinite(lp), np.minimum(1.0, np.abs(lr - lp) / lr), 1.0)
    return float(1.0 - pen.mean())


def apls_tile(gt: DenseGraph, pr: DenseGraph, snap_px: float, min_path_px: float) -> float:
    if gt.empty and pr.empty:
        return 1.0
    if gt.empty or pr.empty:
        return 0.0
    a = _apls_one_way(gt, pr, snap_px, min_path_px)
    b = _apls_one_way(pr, gt, snap_px, min_path_px)
    if a is None and b is None:
        # tiny networks only: score by whether they overlap at all
        return 1.0 if (gt.snap(pr.pts, snap_px) >= 0).any() else 0.0
    a = b if a is None else a
    b = a if b is None else b
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def _topo_one_way(src: DenseGraph, dst: DenseGraph, radius_px: float, match_px: float, snap_px: float):
    """Seeds on src; returns (#src samples matched, #src samples)."""
    seeds = src.ctrl
    proj = dst.snap(src.pts[seeds], snap_px)
    d_src = dijkstra(src.adj, directed=False, indices=seeds, limit=radius_px)
    ok = proj >= 0
    d_dst = dijkstra(dst.adj, directed=False, indices=proj[ok], limit=radius_px) if ok.any() else None
    matched = total = 0
    k = 0
    for s in range(len(seeds)):
        src_nodes = np.flatnonzero(np.isfinite(d_src[s]))
        total += len(src_nodes)
        if not ok[s]:
            continue
        dst_nodes = np.flatnonzero(np.isfinite(d_dst[k]))
        k += 1
        if len(dst_nodes) == 0:
            continue
        dd, _ = cKDTree(dst.pts[dst_nodes]).query(src.pts[src_nodes], k=1)
        matched += int((dd <= match_px).sum())
    return matched, total


def topo_tile(gt: DenseGraph, pr: DenseGraph, radius_px: float, match_px: float, snap_px: float) -> float:
    if gt.empty and pr.empty:
        return 1.0
    if gt.empty or pr.empty:
        return 0.0
    tp_h, n_h = _topo_one_way(gt, pr, radius_px, match_px, snap_px)
    tp_m, n_m = _topo_one_way(pr, gt, radius_px, match_px, snap_px)
    rec = tp_h / n_h if n_h else 0.0
    prec = tp_m / n_m if n_m else 0.0
    return 0.0 if rec + prec == 0 else 2 * prec * rec / (prec + rec)


def score_tile(pred_wkt: str, gt_wkt: str, mpp: float, *, ctrl_step_m=5.0, snap_m=3.0,
               min_path_m=2.0, topo_radius_m=15.0, topo_match_m=2.0) -> dict:
    px = 1.0 / mpp
    gt = DenseGraph(gt_wkt, ctrl_step_m * px)
    pr = DenseGraph(pred_wkt, ctrl_step_m * px)
    return {
        "f1_stats": compute_buffered_centreline_stats(pred_wkt, gt_wkt, mpp),
        "apls": apls_tile(gt, pr, snap_m * px, min_path_m * px),
        "topo": topo_tile(gt, pr, topo_radius_m * px, topo_match_m * px, snap_m * px),
    }


def _score_row(args):
    return score_tile(*args)


def score_dataset(pred_wkts, gt_wkts, mpps, n_jobs: int = 1) -> dict:
    """Full local leaderboard proxy over aligned lists of WKT strings."""
    rows = list(zip(pred_wkts, gt_wkts, mpps))
    if n_jobs > 1:
        from multiprocessing import Pool
        with Pool(n_jobs) as pool:
            res = pool.map(_score_row, rows, chunksize=32)
    else:
        res = [_score_row(r) for r in rows]
    f1 = compute_micro_buffered_f1([r["f1_stats"] for r in res])
    apls = float(np.mean([r["apls"] for r in res]))
    topo = float(np.mean([r["topo"] for r in res]))
    return {
        "score": 0.5 * f1["buffered_f1"] + 0.3 * apls + 0.2 * topo,
        "f1": f1["buffered_f1"], "precision": f1["precision"], "recall": f1["recall"],
        "apls": apls, "topo": topo,
        "per_tile_apls": [r["apls"] for r in res], "per_tile_topo": [r["topo"] for r in res],
    }
