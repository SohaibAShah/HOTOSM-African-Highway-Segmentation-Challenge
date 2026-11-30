#!/usr/bin/env python3
"""
Cross-validated tests on cached validation probability maps:
  1. hysteresis thresholds (seed at `high`, grow connected pixels down to `low`)
  2. a tile-level road / empty classifier used to gate the predicted lines

Every threshold is chosen on four folds and scored on the fifth. Two scoring conventions are
reported because the official handling of "both empty" tiles is not published:
  all    : APLS / TOPO averaged over all tiles, both-empty = 1 (src/topo_metrics.py)
  no-ee  : both-empty tiles left out of the APLS / TOPO averages

Example:
  python scripts/test_gate_hysteresis.py --probs data/processed/val_probs_udfabhh.npz
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label
from shapely import from_wkt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.tune_postproc_full import BASE
from src.postprocessing import hysteresis_mask, mask_to_wkt_multilinestring
from src.topo_metrics import score_tile

EMPTY = "MULTILINESTRING EMPTY"
T = BASE["threshold"]
HIGHS = [0.32, 0.38, 0.44, 0.50]
LOWS = [0.15, 0.20, 0.25, 0.32]
_P = _GT = None


def _init(path, gt):
    global _P, _GT
    _P = np.load(path)["probs"]
    _GT = gt


def _score(i, wkt):
    r = score_tile(wkt, _GT[i][0], _GT[i][1])
    s = r["f1_stats"]
    return [s["tp_pred"], s["total_pred"], s["tp_gt"], s["total_gt"], r["apls"], r["topo"],
            float(wkt.endswith("EMPTY"))]


def _hyst(args):
    i, high, low = args
    p = _P[i].astype(np.float32)
    mask = hysteresis_mask(p, high, low)
    return _score(i, mask_to_wkt_multilinestring(mask, **dict(BASE, threshold=0.5)))


def _base(args):
    """Baseline and low-threshold 'rescue' predictions plus tile features."""
    i, tile_id, mpp = args
    p = _P[i].astype(np.float32)
    wkt = mask_to_wkt_multilinestring(p, **BASE)
    rescue = {t: mask_to_wkt_multilinestring(p, **dict(BASE, threshold=t)) for t in (0.15, 0.05)}
    lines = [] if wkt.endswith("EMPTY") else list(from_wkt(wkt).geoms)
    lengths = [l.length * mpp for l in lines]
    on_line = [p[min(int(y), 255), min(int(x), 255)]
               for l in lines for x, y in (l.interpolate(d).coords[0] for d in np.arange(0, l.length, 2))]
    flat = np.sort(p.ravel())[::-1]
    feats = [p.max(), p.mean(), p.std()]
    feats += [flat[k - 1] for k in (10, 50, 200, 500, 1500)]
    feats += [(p >= t).mean() for t in (0.05, 0.1, 0.2, 0.32, 0.5, 0.7)]
    feats += [label(p >= t)[1] for t in (0.1, 0.32)]
    feats += [sum(lengths), max(lengths, default=0), len(lines),
              np.mean(on_line) if on_line else 0, np.min(on_line) if on_line else 0]
    img = np.asarray(Image.open(PROJECT_ROOT / f"data/raw/images/{tile_id}.png").convert("RGB"), np.float32)
    grey = img.mean(2)
    feats += list(img.mean((0, 1))) + list(img.std((0, 1)))
    feats += [np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean(), mpp]
    return feats, _score(i, wkt), {t: _score(i, w) for t, w in rescue.items()}, _score(i, EMPTY)


def score(rows, ix, no_ee=False):
    r = rows[ix]
    p = r[:, 0].sum() / max(r[:, 1].sum(), 1)
    q = r[:, 2].sum() / max(r[:, 3].sum(), 1)
    f1 = 2 * p * q / max(p + q, 1e-9)
    use = ~((r[:, 3] == 0) & (r[:, 6] == 1)) if no_ee else np.ones(len(r), bool)
    apls, topo = r[use, 4].mean(), r[use, 5].mean()
    return np.array([0.5 * f1 + 0.3 * apls + 0.2 * topo, f1, apls, topo])


def cross_select(options, folds, n, no_ee):
    """Pick the best option on the other folds, apply it to the held-out fold."""
    out = np.zeros_like(next(iter(options.values())))
    picks = []
    for tr, te in folds:
        best = max(options, key=lambda k: score(options[k], tr, no_ee)[0])
        out[te] = options[best][te]
        picks.append(best)
    return score(out, np.arange(n), no_ee), picks, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "logs/gate_hysteresis.jsonl"))
    args = ap.parse_args()

    ids = [str(x) for x in np.load(args.probs)["ids"]]
    n = len(ids)
    df = pd.read_csv(PROJECT_ROOT / "data/raw/Train.csv").set_index("ID").loc[ids]
    gt = list(zip(df.geometry, df.metres_per_pixel))
    road = (~df.geometry.str.contains("EMPTY")).to_numpy().astype(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), road))
    everything = np.arange(n)

    def report(name, rows, extra=""):
        res = {"name": name, "probs": Path(args.probs).name}
        for conv, flag in (("all", False), ("no-ee", True)):
            s = score(rows, everything, flag)
            res[conv] = [round(float(v), 4) for v in s]
        res["pred_empty"] = round(float(rows[:, 6].mean()), 3)
        print(f"{name:34s} all {res['all']}  no-ee {res['no-ee']}  empty {res['pred_empty']} {extra}", flush=True)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")

    print("columns: [score, F1, APLS, TOPO]", flush=True)
    with Pool(args.jobs, initializer=_init, initargs=(args.probs, gt)) as pool:
        b = pool.map(_base, [(i, ids[i], gt[i][1]) for i in range(n)], chunksize=8)
        X = np.array([x[0] for x in b], float)
        base = np.array([x[1] for x in b], float)
        rescue = {t: np.array([x[2][t] for x in b], float) for t in (0.15, 0.05)}
        blank = np.array([x[3] for x in b], float)
        report("baseline (0.32)", base)

        hyst = {}
        for high in HIGHS:
            for low in LOWS:
                if low > high:
                    continue
                rows = np.array(pool.map(_hyst, [(i, high, low) for i in range(n)], chunksize=16), float)
                hyst[(high, low)] = rows
                report(f"hysteresis high {high} low {low}", rows)

    for conv, flag in (("all", False), ("no-ee", True)):
        _, picks, rows = cross_select(hyst, folds, n, flag)
        report(f"hysteresis, cross-selected ({conv})", rows, f"picks {picks}")

    models = {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)),
        "gbdt": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                       min_samples_leaf=30, random_state=0),
    }
    print(f"\nroad/empty decision at 0.32: wrong on {int((base[:, 6] == road).sum())} of {n} tiles")
    for name, make in models.items():
        prob = np.zeros(n)
        for tr, te in folds:
            prob[te] = make().fit(X[tr], road[tr]).predict_proba(X[te])[:, 1]
        acc = ((prob >= 0.5) == road).mean()
        print(f"{name}: out-of-fold AUC {roc_auc_score(road, prob):.4f}, accuracy {acc:.4f}, "
              f"wrong at 0.5: {int(((prob >= 0.5) != road).sum())}")
        gates = {}
        for lo in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            for hi, rt in [(1.01, None), (0.7, 0.15), (0.85, 0.15), (0.7, 0.05), (0.85, 0.05)]:
                rows = base.copy()
                rows[prob < lo] = blank[prob < lo]
                if rt is not None:
                    add = (prob >= hi) & (base[:, 6] == 1)
                    rows[add] = rescue[rt][add]
                gates[(lo, hi, rt)] = rows
        for conv, flag in (("all", False), ("no-ee", True)):
            _, picks, rows = cross_select(gates, folds, n, flag)
            report(f"gate {name}, cross-selected ({conv})", rows, f"picks (drop<, rescue>=, at) {picks}")


if __name__ == "__main__":
    main()
