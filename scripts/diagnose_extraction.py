#!/usr/bin/env python3
"""
Where does the local score go?  Runs on cached validation probabilities (no GPU).

  1. Ceiling: feed the true centrelines, drawn as masks, through line extraction.
  2. Tile categories: empty / non-empty agreement between prediction and reference.
  3. Oracles: fix one error type at a time using the reference, and re-score.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import shapely
from shapely import from_wkt
from shapely.geometry import LineString, MultiLineString

from scripts.tune_postproc_full import BASE
from src.metrics import compute_micro_buffered_f1
from src.postprocessing import mask_to_wkt_multilinestring
from src.topo_metrics import score_tile
from src.utils import wkt_to_raster_mask

EMPTY = "MULTILINESTRING EMPTY"


def lines_of(w):
    g = from_wkt(w)
    if g.is_empty:
        return []
    return list(g.geoms) if hasattr(g, "geoms") else [g]


def to_wkt(lines):
    lines = [l for l in lines if l.length > 0]
    return shapely.to_wkt(MultiLineString(lines), rounding_precision=3) if lines else EMPTY


def extract(prob):
    return mask_to_wkt_multilinestring(prob.astype(np.float32), **BASE)


def from_gt_mask(args):
    gt, thick = args
    return extract((wkt_to_raster_mask(gt, 256, 256, line_thickness=thick) > 0).astype(np.float32))


def samples(line, step=1.0):
    d = np.linspace(0, line.length, max(2, int(np.ceil(line.length / step)) + 1))
    return d, shapely.line_interpolate_point(line, d)


def drop_false_lines(args):
    """Remove predicted lines with less than half their length within 2 m of the reference."""
    pred, gt, mpp = args
    g = MultiLineString(lines_of(gt)) if lines_of(gt) else None
    if g is None:
        return EMPTY
    return to_wkt([l for l in lines_of(pred) if (shapely.distance(samples(l)[1], g) <= 2 / mpp).mean() >= 0.5])


def fill_gaps(args):
    """Add reference stretches the prediction misses, if bounded by covered road at both ends and <= max_m."""
    pred, gt, mpp, max_m = args
    pl = lines_of(pred)
    if not pl:
        return pred
    p = MultiLineString(pl)
    added = []
    for line in lines_of(gt):
        d, pts = samples(line)
        miss = shapely.distance(pts, p) > 1 / mpp
        i = 0
        while i < len(d):
            if not miss[i]:
                i += 1
                continue
            j = i
            while j < len(d) and miss[j]:
                j += 1
            if i > 0 and j < len(d) and d[j] - d[i - 1] <= max_m / mpp:
                seg = [pts[k] for k in range(i - 1, j + 1)]
                ends = [shapely.shortest_line(seg[0], p).coords[1], shapely.shortest_line(seg[-1], p).coords[1]]
                added.append(LineString([ends[0]] + [s.coords[0] for s in seg] + [ends[1]]))
            i = j
    return to_wkt(pl + added)


def stats(args):
    w, mpp = args
    ls = lines_of(w)
    if not ls:
        return (0, 0, 0.0)
    parent = list(range(len(ls)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ls)):
        for j in range(i + 1, len(ls)):
            if ls[i].distance(ls[j]) <= 1.0:
                parent[find(i)] = find(j)
    return (1, len({find(i) for i in range(len(ls))}), sum(l.length for l in ls) * mpp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    data = np.load(PROJECT_ROOT / a.probs)
    ids = [str(x) for x in data["ids"]]
    probs = data["probs"]
    df = pd.read_csv(PROJECT_ROOT / "data/raw/Train.csv").set_index("ID").loc[ids]
    gt, mpp = df.geometry.tolist(), df.metres_per_pixel.tolist()
    n = len(ids)

    with Pool(a.jobs) as pool:
        def score(name, preds, mask=None):
            res = pool.starmap(score_tile, zip(preds, gt, mpp), chunksize=16)
            f1 = compute_micro_buffered_f1([r["f1_stats"] for r in res])
            apls = np.mean([r["apls"] for r in res])
            topo = np.mean([r["topo"] for r in res])
            tot = 0.5 * f1["buffered_f1"] + 0.3 * apls + 0.2 * topo
            print(f"{name:34s} score {tot:.4f}  F1 {f1['buffered_f1']:.4f} (P {f1['precision']:.3f} R {f1['recall']:.3f})"
                  f"  APLS {apls:.4f}  TOPO {topo:.4f}", flush=True)
            return res

        print(f"== {a.probs}: {n} tiles")
        pred = pool.map(extract, list(probs), chunksize=16)
        res = score("prediction (BASE)", pred)

        print("\n== ceiling: true centrelines as masks -> line extraction")
        for t in (3, 5, 7):
            score(f"perfect mask, thickness {t}", pool.map(from_gt_mask, [(g, t) for g in gt], chunksize=16))

        print("\n== tile categories")
        ge = np.array([not lines_of(g) for g in gt])
        pe = np.array([not lines_of(p) for p in pred])
        apls = np.array([r["apls"] for r in res])
        topo = np.array([r["topo"] for r in res])
        for name, m in (("both empty", ge & pe), ("false road (ref empty)", ge & ~pe),
                        ("missed (pred empty)", ~ge & pe), ("both have roads", ~ge & ~pe)):
            print(f"{name:24s} {m.sum():5d} ({m.mean():5.1%})  mean APLS {apls[m].mean():.3f}  TOPO {topo[m].mean():.3f}")

        sp = np.array(pool.map(stats, list(zip(pred, mpp)), chunksize=16))
        sg = np.array(pool.map(stats, list(zip(gt, mpp)), chunksize=16))
        both = ~ge & ~pe
        print("\n== network shape on tiles where both have roads (mean per tile)")
        for name, s in (("reference", sg), ("prediction", sp)):
            print(f"{name:11s} components {s[both, 1].mean():.2f}  length {s[both, 2].mean():.1f} m")
        print(f"tiles with more pred components than reference: {(sp[both, 1] > sg[both, 1]).mean():.1%}")

        print("\n== oracles (each fixes one error type using the reference)")
        score("no false-road tiles", [EMPTY if e else p for p, e in zip(pred, ge)])
        score("recover missed tiles", [g if (pp and not e) else p for p, g, e, pp in zip(pred, gt, ge, pe)])
        score("empty/non-empty decided perfectly",
              [EMPTY if e else (g if pp else p) for p, g, e, pp in zip(pred, gt, ge, pe)])
        score("drop false lines", pool.map(drop_false_lines, list(zip(pred, gt, mpp)), chunksize=16))
        for mx in (5, 10, 20, 1000):
            score(f"fill gaps <= {mx} m",
                  pool.map(fill_gaps, [(p, g, m, mx) for p, g, m in zip(pred, gt, mpp)], chunksize=16))


if __name__ == "__main__":
    main()
