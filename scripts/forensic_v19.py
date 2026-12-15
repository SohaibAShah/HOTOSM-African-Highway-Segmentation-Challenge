#!/usr/bin/env python3
"""
Forensics on the v19 blend (cached 4-flip validation probabilities, hysteresis 0.44/0.25).

  1. grouped 5-fold file by mosaic component, and what can be scored without spatial leakage
  2. buffered F1 (P/R) at 1/2/3/5 m, APLS, TOPO, empty-tile confusion matrix
  3. WKT junction noding check on the submitted v19 file
  4. best (dx, dy) shift between probability maps and GT, per tile and per mosaic component
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from shapely import from_wkt
from shapely.affinity import translate
from shapely.geometry import Point, box
from shapely.strtree import STRtree
from sklearn.model_selection import GroupKFold

from scripts.tune_postproc_full import BASE
from src.metrics import compute_buffered_centreline_stats
from src.mosaic import components, load_neighbours
from src.postprocessing import hysteresis_mask, mask_to_wkt_multilinestring
from src.topo_metrics import score_tile
from src.utils import wkt_to_raster_mask

PROBS = ROOT / "data/processed/val_probs_bhc_tta_4.npz"
SUB = ROOT / "submissions/sub_v19_bhc_hyst44_25.csv"
BUFFERS = (1.0, 2.0, 3.0, 5.0)
R = 16  # shift search radius, px
EMPTY = "MULTILINESTRING EMPTY"


def predict(p):
    mask = hysteresis_mask(p.astype(np.float32), 0.44, 0.25)
    return mask_to_wkt_multilinestring(mask, **dict(BASE, threshold=0.5))


def evaluate(args):
    pred, gt, mpp = args
    r = score_tile(pred, gt, mpp)
    f1 = {b: compute_buffered_centreline_stats(pred, gt, mpp, buffer_metres=b) for b in BUFFERS}
    return f1, r["apls"], r["topo"], pred.endswith("EMPTY"), gt.endswith("EMPTY")


def summary(res, ix, no_ee=False):
    out = {"tiles": len(ix)}
    for b in BUFFERS:
        s = [res[i][0][b] for i in ix]
        p = sum(x["tp_pred"] for x in s) / max(sum(x["total_pred"] for x in s), 1)
        q = sum(x["tp_gt"] for x in s) / max(sum(x["total_gt"] for x in s), 1)
        out[f"f1_{b:g}m"] = (round(2 * p * q / max(p + q, 1e-9), 4), round(p, 4), round(q, 4))
    use = [i for i in ix if not (no_ee and res[i][3] and res[i][4])]
    apls = float(np.mean([res[i][1] for i in use]))
    topo = float(np.mean([res[i][2] for i in use]))
    out.update(apls=round(apls, 4), topo=round(topo, 4),
               score=round(0.5 * out["f1_1m"][0] + 0.3 * apls + 0.2 * topo, 4))
    return out


def show(name, res, ix):
    print(f"\n== {name} (n={len(ix)})")
    if not len(ix):
        print("   no tiles")
        return
    for conv, flag in (("all", False), ("no-ee", True)):
        s = summary(res, ix, flag)
        print(f"   [{conv:5s}] score {s['score']}  APLS {s['apls']}  TOPO {s['topo']}")
    for b in BUFFERS:
        f, p, q = s[f"f1_{b:g}m"]
        print(f"   CF1 {b:g} m: {f}  (precision {p}, recall {q})")


def shift_table(args):
    """Sum of predicted probability under the GT line pixels for every (dy, dx)."""
    prob, gt = args
    ys, xs = np.nonzero(wkt_to_raster_mask(gt, 256, 256, line_thickness=1))
    table = np.zeros((2 * R + 1, 2 * R + 1))
    count = np.zeros_like(table)
    prob = prob.astype(np.float32)
    for a, dy in enumerate(range(-R, R + 1)):
        for b, dx in enumerate(range(-R, R + 1)):
            y, x = ys + dy, xs + dx
            ok = (y >= 0) & (y < 256) & (x >= 0) & (x < 256)
            table[a, b] = prob[y[ok], x[ok]].sum()
            count[a, b] = ok.sum()
    return table, count


def best_shift(table, count):
    mean = np.where(count >= 0.7 * count[R, R], table / np.maximum(count, 1), -1)
    a, b = np.unravel_index(np.argmax(mean), mean.shape)
    return b - R, a - R, float(mean[a, b]), float(mean[R, R])  # dx, dy, best, unshifted


def shifted(wkt, dx, dy):
    """Prediction moved by (-dx, -dy), i.e. onto the GT frame, clipped to the tile."""
    if wkt.endswith("EMPTY") or (dx == 0 and dy == 0):
        return wkt
    g = translate(from_wkt(wkt), -dx, -dy).intersection(box(0, 0, 256, 256))
    lines = [l for l in getattr(g, "geoms", [g]) if l.geom_type == "LineString" and l.length > 0]
    return "MULTILINESTRING (" + ", ".join(
        "(" + ", ".join(f"{x:.3f} {y:.3f}" for x, y in l.coords) + ")" for l in lines) + ")" if lines else EMPTY


def noding(wkt):
    """(contacts between lines, contacts that are not a shared exact vertex, dangling near misses)."""
    if wkt.endswith("EMPTY"):
        return 0, 0, 0
    lines = list(from_wkt(wkt).geoms)
    verts = [set(l.coords) for l in lines]
    tree = STRtree(lines)
    contacts = bad = near = 0
    for i, line in enumerate(lines):
        for j in tree.query(line):
            if j <= i:
                continue
            inter = line.intersection(lines[j])
            if inter.is_empty:
                continue
            for part in getattr(inter, "geoms", [inter]):
                pts = [part.coords[0], part.coords[-1]] if part.geom_type == "LineString" else [part.coords[0]]
                for p in set(pts):
                    contacts += 1
                    bad += not (p in verts[i] and p in verts[j])
        for end in (line.coords[0], line.coords[-1]):
            if min(end[0], end[1], 256 - end[0], 256 - end[1]) <= 1:
                continue
            if any(end in v for k, v in enumerate(verts) if k != i):
                continue
            if any(0 < lines[j].distance(Point(end)) <= 1.5 for j in tree.query(Point(end).buffer(1.5)) if j != i):
                near += 1
    return contacts, bad, near


def main():
    z = np.load(PROBS)
    ids, probs = [str(x) for x in z["ids"]], z["probs"]
    n = len(ids)
    train = pd.read_csv(ROOT / "data/raw/Train.csv")
    df = train.set_index("ID").loc[ids]
    gts, mpps = list(df.geometry), list(df.metres_per_pixel)
    comp = components()

    # ---- grouped folds over all labelled tiles
    groups = np.array([comp[i] for i in train.ID])
    fold = np.zeros(len(train), int)
    for k, (_, va) in enumerate(GroupKFold(5).split(train, groups=groups)):
        fold[va] = k
    pd.DataFrame({"ID": train.ID, "component": groups, "fold": fold}).to_csv(
        ROOT / "data/processed/folds_mosaic5.csv", index=False)
    sizes = Counter(comp.values())
    print(f"components: {len(sizes)} total, {sum(v > 1 for v in sizes.values())} with 2+ tiles; "
          f"largest {sizes.most_common(3)}")
    print("grouped folds, labelled tiles per fold:", np.bincount(fold).tolist(),
          "| shared components between folds:",
          sum(len(set(groups[fold == a]) & set(groups[fold == b])) for a in range(5) for b in range(a)))

    # ---- leakage of the existing v19 validation split
    val = set(ids)
    trained_on = [i for i in train.ID if i not in val]
    seen_comp = {comp[i] for i in trained_on}
    clean = [k for k, i in enumerate(ids) if comp[i] not in seen_comp]
    all_ids, right, down = load_neighbours()
    pos = {t: k for k, t in enumerate(all_ids)}
    nb = [[] for _ in all_ids]
    for arr in (right, down):
        for a in np.flatnonzero(arr >= 0):
            nb[a].append(arr[a])
            nb[arr[a]].append(a)
    trained = set(trained_on)
    n_train_nb = np.array([sum(all_ids[m] in trained for m in nb[pos[i]]) for i in ids])
    print(f"v19 validation tiles: {n}; in a component with NO v19 training tile: {len(clean)}; "
          f"touching 0 / 1+ training tiles: {(n_train_nb == 0).sum()} / {(n_train_nb > 0).sum()}")

    with Pool(3) as pool:
        preds = pool.map(predict, probs, chunksize=16)
        res = pool.map(evaluate, list(zip(preds, gts, mpps)), chunksize=8)
        show("full v19 validation split (spatially leaked)", res, np.arange(n))
        show("tiles in components never trained on", res, np.array(clean, int))
        show("val tiles with no adjacent training tile", res, np.flatnonzero(n_train_nb == 0))
        show("val tiles with 1+ adjacent training tile", res, np.flatnonzero(n_train_nb > 0))

        gt_e = np.array([r[4] for r in res])
        pr_e = np.array([r[3] for r in res])
        print("\n== empty-tile confusion matrix (rows GT, columns prediction)")
        print("                 pred empty  pred roads")
        for name, g in (("GT empty", True), ("GT roads", False)):
            print(f"   {name:10s} {((gt_e == g) & pr_e).sum():12d} {((gt_e == g) & ~pr_e).sum():11d}")

        # ---- noding
        sub = pd.read_csv(SUB)
        for name, wkts in (("submitted v19 test file", list(sub.geometry)), ("v19 validation predictions", preds)):
            t = np.array(pool.map(noding, wkts, chunksize=32))
            print(f"\n== noding, {name}: {t[:, 0].sum()} line contacts, {t[:, 1].sum()} not at a shared vertex "
                  f"({(t[:, 1] > 0).sum()} tiles); dangling ends within 1.5 px of another line: {t[:, 2].sum()}")

        # ---- offsets
        road = [k for k in range(n) if not gts[k].endswith("EMPTY")]
        tables = dict(zip(road, pool.map(shift_table, [(probs[k], gts[k]) for k in road], chunksize=4)))

        per_tile = {k: best_shift(*tables[k]) for k in road}
        # a tile shift is only meaningful if the model found something under the shifted line
        sure = [k for k, (_, _, best, _) in per_tile.items() if best >= 0.3 and tables[k][1][R, R] >= 60]
        off = np.array([np.hypot(per_tile[k][0], per_tile[k][1]) * mpps[k] for k in sure])
        gain = np.array([per_tile[k][2] - per_tile[k][3] for k in sure])
        edge = np.array([max(abs(per_tile[k][0]), abs(per_tile[k][1])) == R for k in sure])
        print(f"\n== per-tile best shift: {len(sure)} of {len(road)} road tiles have a measurable shift")
        print(f"   offset > 1.5 m: {(off > 1.5).mean():.1%}; > 1.5 m AND mean prob gain >= 0.1: "
              f"{((off > 1.5) & (gain >= 0.1)).mean():.1%}; at search limit {edge.mean():.1%}")
        print("   offset metres percentiles 25/50/75/90:", np.percentile(off, [25, 50, 75, 90]).round(2))
        vec = np.array([(per_tile[k][0] * mpps[k], per_tile[k][1] * mpps[k]) for k in sure])
        print(f"   mean vector (dx, dy) m: {vec.mean(0).round(2)}; median: {np.median(vec, 0).round(2)}; "
              f"std: {vec.std(0).round(2)}")

        by_comp = {}
        for k in road:
            by_comp.setdefault(comp[ids[k]], []).append(k)
        total = [sum(tables[k][j] for k in road) for j in (0, 1)]
        gdx, gdy = best_shift(*total)[:2]
        rows = []
        for c, ks in sorted(by_comp.items(), key=lambda kv: -len(kv[1])):
            dx, dy, best, zero = best_shift(*[sum(tables[k][j] for k in ks) for j in (0, 1)])
            mpp = float(np.median([mpps[k] for k in ks]))
            rows.append(dict(component=c, val_road_tiles=len(ks), mpp=mpp, dx_px=int(dx), dy_px=int(dy),
                             dx_m=round(dx * mpp, 2), dy_m=round(dy * mpp, 2),
                             prob_gain=round(best - zero, 4)))
        tab = pd.DataFrame(rows)
        tab.to_csv(ROOT / "logs/offsets_by_component.csv", index=False)
        big = tab[tab.val_road_tiles >= 5]
        print(f"\n== per-component shift (global best shift: dx {gdx}, dy {gdy} px)")
        print(f"   components with val road tiles: {len(tab)}; with 5+: {len(big)}")
        print(big.head(20).to_string(index=False))
        mag = np.hypot(big.dx_m, big.dy_m)
        print(f"   components (5+) with |shift| > 1.5 m: {(mag > 1.5).sum()} of {len(big)}")

        # ---- oracle effect on the metrics (uses GT, an upper bound, not usable on test)
        variants = {
            "no shift": [(0, 0)] * n,
            "oracle global shift": [(gdx, gdy)] * n,
            "oracle per-component shift": [(0, 0)] * n,
            "oracle per-tile shift": [(0, 0)] * n,
        }
        look = {r["component"]: (r["dx_px"], r["dy_px"]) for r in rows}
        for k in road:
            variants["oracle per-component shift"][k] = look[comp[ids[k]]]
        for k in sure:
            variants["oracle per-tile shift"][k] = per_tile[k][:2]
        for name, s in variants.items():
            moved = [shifted(p, *v) for p, v in zip(preds, s)]
            show(name, pool.map(evaluate, list(zip(moved, gts, mpps)), chunksize=8), np.arange(n))


if __name__ == "__main__":
    main()
