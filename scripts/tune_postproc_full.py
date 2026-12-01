#!/usr/bin/env python3
"""
Tune post-processing against the full local score (0.5 F1 + 0.3 APLS + 0.2 TOPO)
using cached validation probability maps from scripts/cache_val_probs.py.

Example:
  python scripts/tune_postproc_full.py --probs data/processed/val_probs_v5.npz \
      --grid threshold=0.28,0.32,0.36 border_extend_px=0,8,12
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import itertools
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.postprocessing import hysteresis_mask, mask_to_wkt_scaled
from src.topo_metrics import score_tile
from src.metrics import compute_micro_buffered_f1

# v5 settings = baseline
BASE = dict(threshold=0.32, min_component_pixels=10, bridge_gaps=True, max_gap_px=10,
            simplify_tolerance=0.60, border_extend_px=0.0)

_PROBS = None


def _init(path):
    global _PROBS
    _PROBS = np.load(path)["probs"]


def _pp(args):
    """Extra cfg keys: hyst_high / hyst_low (hysteresis instead of a threshold).
    Maps stored larger than 256 px are vectorised at that size and scaled back."""
    i, cfg = args
    cfg = dict(cfg)
    high, low = cfg.pop("hyst_high", 0), cfg.pop("hyst_low", 0)
    prob = _PROBS[i].astype(np.float32)
    if high:
        prob, cfg["threshold"] = hysteresis_mask(prob, high, low), 0.5
    return mask_to_wkt_scaled(prob, out_size=256, **cfg)


def parse_grid(items):
    grid = {}
    for it in items:
        k, v = it.split("=")
        vals = []
        for x in v.split(","):
            if x in ("True", "False"):
                vals.append(x == "True")
            else:
                vals.append(float(x) if "." in x else int(x))
        grid[k] = vals
    return grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probs", required=True)
    p.add_argument("--grid", nargs="*", default=[])
    p.add_argument("--base", default=None, help="JSON dict overriding BASE settings")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", default=None, help="Append JSON lines with results")
    args = p.parse_args()

    base = dict(BASE, **(json.loads(args.base) if args.base else {}))
    data = np.load(args.probs)
    ids = [str(x) for x in data["ids"]]
    n = len(ids)
    gt = pd.read_csv(PROJECT_ROOT / "data/raw/Train.csv").set_index("ID").loc[ids]
    gt_wkts, mpps = gt["geometry"].tolist(), gt["metres_per_pixel"].tolist()

    grid = parse_grid(args.grid)
    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys])) or [()]
    print(f"{n} val tiles | {len(combos)} configs | base {base}", flush=True)

    results = []
    with Pool(args.jobs, initializer=_init, initargs=(args.probs,)) as pool:
        for combo in combos:
            cfg = dict(base, **dict(zip(keys, combo)))
            t = time.time()
            preds = pool.map(_pp, [(i, cfg) for i in range(n)], chunksize=16)
            res = pool.starmap(score_tile, zip(preds, gt_wkts, mpps), chunksize=16)
            f1 = compute_micro_buffered_f1([x["f1_stats"] for x in res])
            apls = float(np.mean([x["apls"] for x in res]))
            topo = float(np.mean([x["topo"] for x in res]))
            # "no-ee": APLS/TOPO excluding tiles where truth and prediction are both empty
            ee = np.array([g == "MULTILINESTRING EMPTY" and q == "MULTILINESTRING EMPTY" for g, q in zip(gt_wkts, preds)])
            apls_ne = float(np.mean([x["apls"] for x, e in zip(res, ee) if not e]))
            topo_ne = float(np.mean([x["topo"] for x, e in zip(res, ee) if not e]))
            r = dict(score=0.5 * f1["buffered_f1"] + 0.3 * apls + 0.2 * topo,
                     no_ee=0.5 * f1["buffered_f1"] + 0.3 * apls_ne + 0.2 * topo_ne, f1=f1["buffered_f1"],
                     precision=f1["precision"], recall=f1["recall"], apls=apls, topo=topo)
            empty = float(np.mean([w == "MULTILINESTRING EMPTY" for w in preds]))
            row = {**dict(zip(keys, combo)), **{k: round(v, 4) for k, v in r.items()}, "pred_empty": round(empty, 3)}
            results.append(row)
            print(json.dumps(row), f"({time.time() - t:.0f}s)", flush=True)
            if args.out:
                with open(args.out, "a") as fh:
                    fh.write(json.dumps({**cfg, **row}) + "\n")

    best = max(results, key=lambda x: x["score"])
    print("\nBEST:", json.dumps(best))


if __name__ == "__main__":
    main()
