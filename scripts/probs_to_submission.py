#!/usr/bin/env python3
"""
Convert cached test probability maps (from cache_val_probs.py --csv data/raw/Test.csv)
into a Zindi submission CSV, using the same post-processing as tune_postproc_full.py.

Example:
  python scripts/probs_to_submission.py --probs data/processed/val_probs_test_plain40.npz \
      --out submissions/sub_v9_unetpp_plain40.csv --base '{"threshold": 0.32}'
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
from shapely import wkt
from shapely.geometry import LineString, MultiLineString

from scripts.tune_postproc_full import BASE
from src.postprocessing import hysteresis_mask, mask_to_wkt_multilinestring

_PROBS = None
_CFG = None
_HYST = None


def _init(path, cfg, hyst=None):
    global _PROBS, _CFG, _HYST
    _PROBS = np.load(path)["probs"]
    _CFG = cfg
    _HYST = hyst


def _normalise(g: str) -> str:
    """Force output to MULTILINESTRING / MULTILINESTRING EMPTY (same rules as fix_wkt_format.py)."""
    if not isinstance(g, str) or not g.strip():
        return "MULTILINESTRING EMPTY"
    geom = wkt.loads(g)
    if geom.is_empty:
        return "MULTILINESTRING EMPTY"
    if isinstance(geom, LineString):
        geom = MultiLineString([geom])
    elif not isinstance(geom, MultiLineString):
        lines = [x for x in getattr(geom, "geoms", []) if isinstance(x, LineString)]
        if not lines:
            return "MULTILINESTRING EMPTY"
        geom = MultiLineString(lines)
    return geom.wkt


def _pp(i):
    prob, cfg = _PROBS[i].astype(np.float32), _CFG
    if _HYST:
        prob, cfg = hysteresis_mask(prob, *_HYST), dict(cfg, threshold=0.5)
    return _normalise(mask_to_wkt_multilinestring(prob, **cfg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test-csv", default=str(PROJECT_ROOT / "data/raw/Test.csv"))
    p.add_argument("--base", default=None, help="JSON dict overriding BASE post-processing settings")
    p.add_argument("--hysteresis", nargs=2, type=float, default=None, metavar=("HIGH", "LOW"),
                   help="Keep pixels >= LOW in regions that reach HIGH (replaces the single threshold)")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()

    cfg = dict(BASE, **(json.loads(args.base) if args.base else {}))
    ids = np.load(args.probs)["ids"].astype(str)
    print(f"{len(ids)} maps | cfg {cfg} | hysteresis {args.hysteresis}")

    with Pool(args.jobs, initializer=_init, initargs=(args.probs, cfg, args.hysteresis)) as pool:
        geoms = pool.map(_pp, range(len(ids)), chunksize=32)

    pred = dict(zip(ids, geoms))
    test_ids = pd.read_csv(args.test_csv)["ID"].astype(str)
    missing = [i for i in test_ids if i not in pred]
    if missing:
        raise SystemExit(f"{len(missing)} test IDs have no prediction, e.g. {missing[:3]}")

    sub = pd.DataFrame({"ID": test_ids, "geometry": [pred[i] for i in test_ids], "metres_per_pixel": ""})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    n_empty = (sub.geometry == "MULTILINESTRING EMPTY").sum()
    print(f"Wrote {args.out}: {len(sub)} rows, {n_empty} empty ({n_empty / len(sub):.1%})")


if __name__ == "__main__":
    main()
