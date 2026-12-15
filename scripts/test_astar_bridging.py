#!/usr/bin/env python3
"""
Probability-guided gap bridging, tested on cached validation maps.

From each dead end of the skeleton, look for road pixels within `radius` metres inside a cone along the
end's direction, take the cheapest path through -log(probability), and keep it when the mean probability
along it is at least `floor`. Compared with the current pipeline (hysteresis + 10 px straight bridging).

  python scripts/test_astar_bridging.py --probs data/processed/val_probs_bhc.npz
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import label
from skimage.graph import route_through_array

import scripts.test_gate_hysteresis as G
from scripts.tune_postproc_full import BASE
from src.postprocessing import bridge_endpoints, extract_paths, hysteresis_mask, thin_mask
from shapely.geometry import LineString, MultiLineString


def dead_ends(sk, back=8):
    """(row, col, unit direction pointing outwards, pixels walked back) for every degree-1 skeleton pixel."""
    out = []
    for trace in extract_paths(sk):
        for path in (trace, trace[::-1]):
            r, c = path[0]
            window = sk[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
            if window.sum() != 2:
                continue
            q = path[min(back, len(path) - 1)]
            d = np.array([r - q[0], c - q[1]], float)
            n = np.linalg.norm(d)
            if n > 0:
                out.append((r, c, d / n, set(path[:back * 3])))
    return out


def bridge(sk, prob, mpp, radius_m, cos_min, floor):
    radius = radius_m / mpp
    cost = -np.log(np.clip(prob, 1e-3, 1.0)) + 0.05
    added = np.zeros_like(sk, dtype=np.uint8)
    h, w = sk.shape
    rows, cols = np.nonzero(sk)
    for r, c, d, own in dead_ends(sk):
        dr, dc = rows - r, cols - c
        dist = np.hypot(dr, dc)
        ok = (dist > 2) & (dist <= radius)
        ok &= (dr * d[0] + dc * d[1]) >= cos_min * np.maximum(dist, 1e-9)
        candidates = [(dist[k], rows[k], cols[k]) for k in np.flatnonzero(ok) if (rows[k], cols[k]) not in own]
        if not candidates:
            continue
        _, tr, tc = min(candidates)
        m = 6
        r0, r1 = max(min(r, tr) - m, 0), min(max(r, tr) + m + 1, h)
        c0, c1 = max(min(c, tc) - m, 0), min(max(c, tc) + m + 1, w)
        path, _ = route_through_array(cost[r0:r1, c0:c1], (r - r0, c - c0), (tr - r0, tc - c0),
                                      fully_connected=True, geometric=True)
        path = np.array(path) + (r0, c0)
        if len(path) <= 1.6 * np.hypot(tr - r, tc - c) + 2 and prob[path[:, 0], path[:, 1]].mean() >= floor:
            added[path[:, 0], path[:, 1]] = 1
    if not added.any():
        return sk
    merged = sk | added.astype(bool)
    return thin_mask(np.pad(merged, 1))[1:-1, 1:-1] > 0


def vectorise(prob, mpp, cfg):
    mask = hysteresis_mask(prob, 0.44, 0.25) > 0
    if not mask.any():
        return "MULTILINESTRING EMPTY"
    sk = thin_mask(np.pad(mask, 1))[1:-1, 1:-1] > 0
    sk = bridge_endpoints(sk.astype(np.uint8), max_gap_px=BASE["max_gap_px"]) > 0
    if cfg is not None:
        sk = bridge(sk, prob, mpp, *cfg)
    comps, _ = label(sk, structure=np.ones((3, 3)))
    keep = np.bincount(comps.ravel()) >= BASE["min_component_pixels"]
    keep[0] = False
    lines = []
    for trace in extract_paths(keep[comps]):
        line = LineString([(c + 0.5, r + 0.5) for r, c in trace]).simplify(BASE["simplify_tolerance"])
        if line.length > 0:
            lines.append(line)
    return MultiLineString(lines).wkt if lines else "MULTILINESTRING EMPTY"


def _one(args):
    i, mpp, cfg = args
    return G._score(i, vectorise(G._P[i].astype(np.float32), mpp, cfg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    ids = [str(x) for x in np.load(args.probs)["ids"]]
    df = pd.read_csv(PROJECT_ROOT / "data/raw/Train.csv").set_index("ID").loc[ids]
    gt = list(zip(df.geometry, df.metres_per_pixel))
    ix = np.arange(len(ids))
    configs = [None] + [(r, c, f) for r in (6, 12, 20) for c, f in ((0.8, 0.05), (0.8, 0.15), (0.6, 0.15))]
    with Pool(args.jobs, initializer=G._init, initargs=(args.probs, gt)) as pool:
        for cfg in configs:
            rows = np.array(pool.map(_one, [(i, gt[i][1], cfg) for i in ix], chunksize=16), float)
            a, b = G.score(rows, ix), G.score(rows, ix, True)
            res = {"radius_cos_floor": cfg, "all": [round(float(v), 4) for v in a], "no_ee": round(float(b[0]), 4)}
            print(json.dumps(res), flush=True)
            with open(PROJECT_ROOT / "logs/astar_bridging.jsonl", "a") as fh:
                fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
