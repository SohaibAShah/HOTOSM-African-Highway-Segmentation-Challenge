#!/usr/bin/env python3
"""Follow-up to diagnose_extraction.py: position vs absence errors, and tile-level empty rules."""
import sys
from multiprocessing import Pool
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from scripts.diagnose_extraction import EMPTY, lines_of
from scripts.tune_postproc_full import BASE
from src.metrics import compute_buffered_centreline_stats, compute_micro_buffered_f1
from src.postprocessing import mask_to_wkt_multilinestring
from src.topo_metrics import score_tile


def extract(args):
    prob, thr = args
    return mask_to_wkt_multilinestring(prob.astype(np.float32), **dict(BASE, threshold=thr))


def length_m(w, mpp):
    return sum(l.length for l in lines_of(w)) * mpp


def main():
    data = np.load(PROJECT_ROOT / sys.argv[1])
    ids, probs = [str(x) for x in data["ids"]], data["probs"]
    df = pd.read_csv(PROJECT_ROOT / "data/raw/Train.csv").set_index("ID").loc[ids]
    gt, mpp = df.geometry.tolist(), df.metres_per_pixel.tolist()
    with Pool(4) as pool:
        preds = {t: pool.map(extract, [(p, t) for p in probs], chunksize=16) for t in (0.32, 0.15, 0.05)}
        pred = preds[0.32]
        print("== F1 as the match buffer widens (leaderboard uses 1 m)")
        for b in (1, 2, 3, 5, 10):
            s = pool.starmap(compute_buffered_centreline_stats, [(p, g, m, b) for p, g, m in zip(pred, gt, mpp)], chunksize=16)
            r = compute_micro_buffered_f1(s)
            print(f"buffer {b:2d} m  F1 {r['buffered_f1']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}")

        gl = np.array([length_m(g, m) for g, m in zip(gt, mpp)])
        pl = np.array([length_m(p, m) for p, m in zip(pred, mpp)])
        miss, false = (gl > 0) & (pl == 0), (gl == 0) & (pl > 0)
        q = lambda x: np.percentile(x, [25, 50, 75]).round(1).tolist()
        print("\nroad length per tile, quartiles (m)")
        print("reference, all road tiles ", q(gl[gl > 0]))
        print("reference, missed tiles   ", q(gl[miss]))
        print("prediction, false tiles   ", q(pl[false]))
        for t in (0.15, 0.05):
            rec = sum(preds[t][i] != EMPTY for i in np.flatnonzero(miss))
            fp = sum(preds[t][i] != EMPTY for i in np.flatnonzero((gl == 0) & (pl == 0)))
            print(f"at th {t}: {rec}/{miss.sum()} missed tiles get a line; {fp}/{((gl == 0) & (pl == 0)).sum()} correct empties lose it")

        def score(name, ps):
            res = pool.starmap(score_tile, zip(ps, gt, mpp), chunksize=16)
            f1 = compute_micro_buffered_f1([r["f1_stats"] for r in res])["buffered_f1"]
            a, t = np.mean([r["apls"] for r in res]), np.mean([r["topo"] for r in res])
            print(f"{name:40s} score {.5*f1+.3*a+.2*t:.4f}  F1 {f1:.4f}  APLS {a:.4f}  TOPO {t:.4f}", flush=True)

        print("\n== tile-level rules (no reference used)")
        score("BASE", pred)
        for L in (5, 10, 15):
            score(f"empty if predicted road < {L} m", [EMPTY if l < L else p for p, l in zip(pred, pl)])
        for t in (0.15, 0.05):
            score(f"if empty at 0.32, retry at {t}", [preds[t][i] if pred[i] == EMPTY else pred[i] for i in range(len(ids))])


if __name__ == "__main__":
    main()
