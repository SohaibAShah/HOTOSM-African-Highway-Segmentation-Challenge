#!/usr/bin/env python3
"""
Train the multi-task Swin-B + FPN model on one grouped (whole-mosaic) fold, or predict with it.

Train:
  python scripts/train_multitask.py --satlas weights/aerial_swinb_si.pth --fold 1 --out-dir runs/swinb_f1
Predict test tiles (each tile alone, no neighbour pixels):
  python scripts/train_multitask.py --predict data/raw/Test.csv --checkpoint runs/swinb_f1/best.pth \
      --out-probs test_probs_swinb.npz

Validation scores each held-out tile alone. The threshold is picked from the explicit grid below on the
held-out fold, so the reported best score is slightly optimistic.
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.multitask import MosaicCrops, SwinFPN, multitask_loss, predict_tiles
from src.postprocessing import hysteresis_mask, mask_to_wkt_multilinestring
from src.topo_metrics import score_tile

VECTORISE = dict(threshold=0.5, min_component_pixels=10, bridge_gaps=True, max_gap_px=10,
                 simplify_tolerance=0.60)
GRID = [(head, high, low) for head in (0, 1) for high, low in ((0.35, 0.2), (0.45, 0.25), (0.55, 0.35))]


def _one(args):
    probs, gt, mpp, high, low = args
    wkt = mask_to_wkt_multilinestring(hysteresis_mask(probs.astype(np.float32), high, low), **VECTORISE)
    r = score_tile(wkt, gt, mpp)
    s = r["f1_stats"]
    return s["tp_pred"], s["total_pred"], s["tp_gt"], s["total_gt"], r["apls"], r["topo"]


def evaluate(probs, df, jobs):
    results = []
    with Pool(jobs) as pool:
        for head, high, low in GRID:
            rows = np.array(pool.map(_one, [(probs[i, head], g, m, high, low) for i, (g, m) in
                                            enumerate(zip(df.geometry, df.metres_per_pixel))], chunksize=8), float)
            p = rows[:, 0].sum() / max(rows[:, 1].sum(), 1)
            q = rows[:, 2].sum() / max(rows[:, 3].sum(), 1)
            f1 = 2 * p * q / max(p + q, 1e-9)
            apls, topo = rows[:, 4].mean(), rows[:, 5].mean()
            results.append(dict(head=("centre", "mask")[head], high=high, low=low,
                                score=round(0.5 * f1 + 0.3 * apls + 0.2 * topo, 4), cf1=round(f1, 4),
                                precision=round(p, 4), recall=round(q, 4),
                                apls=round(float(apls), 4), topo=round(float(topo), 4)))
    return max(results, key=lambda r: r["score"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=str(ROOT / "data/raw/Train.csv"))
    ap.add_argument("--image-dir", default=str(ROOT / "data/raw/images"))
    ap.add_argument("--folds", default=str(ROOT / "data/processed/folds_mosaic5.csv"))
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--satlas", default=None, help="aerial_swinb_si.pth; 'none' for random init")
    ap.add_argument("--gsd", type=float, default=0.30, help="common metres per pixel")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples-per-epoch", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accumulate", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder-lr-mult", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out-dir", default=str(ROOT / "runs/swinb"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-val", type=int, default=0, help="smoke test only")
    ap.add_argument("--predict", default=None, help="CSV with ID and metres_per_pixel")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out-probs", default=None)
    ap.add_argument("--head", choices=("centre", "mask"), default="centre")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.predict:
        if not (args.checkpoint and args.out_probs):
            ap.error("--predict needs --checkpoint and --out-probs")
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = SwinFPN()
        model.load_state_dict(ck["model"])
        df = pd.read_csv(args.predict)
        probs = predict_tiles(model.to(device), df, args.image_dir, ck["gsd"], device,
                              args.batch_size, args.workers)
        # same layout as the other cached probability files, for scripts/probs_to_submission.py
        np.savez_compressed(args.out_probs, ids=np.array(df.ID, dtype=str),
                            probs=probs[:, 0 if args.head == "centre" else 1])
        print("wrote", args.out_probs)
        return

    if args.satlas is None:
        ap.error("--satlas PATH is required (or --satlas none for a smoke test)")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.train_csv)
    folds = pd.read_csv(args.folds)
    df = df.merge(folds[["ID", "component", "fold"]], on="ID", validate="one_to_one")
    train, val = df[df.fold != args.fold], df[df.fold == args.fold]
    assert not set(train.component) & set(val.component), "a mosaic is in both train and validation"
    if args.limit_val:
        val = val.iloc[:args.limit_val]
    print(f"fold {args.fold}: {len(train)} train tiles, {len(val)} validation tiles, gsd {args.gsd}")

    loader = DataLoader(MosaicCrops(train, args.image_dir, args.gsd, args.samples_per_epoch),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
                        worker_init_fn=_seed_worker)
    model = SwinFPN(None if args.satlas == "none" else args.satlas).to(device)
    encoder = list(model.backbone.parameters())
    ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": encoder, "lr": args.lr * args.encoder_lr_mult},
                             {"params": rest, "lr": args.lr}], weight_decay=0.01)
    steps = args.epochs * (len(loader) // args.accumulate)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    start, best = 0, 0.0
    last = out / "last.pth"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["gsd"] != args.gsd or ck["fold"] != args.fold:
            raise SystemExit("last.pth was trained with a different --gsd or --fold")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"], ck["best"]
        print(f"resume from epoch {start}, best {best}")

    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        for step, (x, target, valid) in enumerate(loader, 1):
            x, target, valid = x.to(device), target.to(device), valid.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                y = model(x)
            loss, parts = multitask_loss(y, target, valid)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is not finite at epoch {epoch} step {step}: {parts}")
            (loss / args.accumulate).backward()
            if step % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        msg = f"Epoch {epoch}/{args.epochs} loss {np.mean(losses):.4f} " + \
              " ".join(f"{k} {v:.3f}" for k, v in parts.items()) + f" ({time.time() - t0:.0f}s)"
        print(msg, flush=True)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            probs = predict_tiles(model, val, args.image_dir, args.gsd, device, args.batch_size,
                                  args.workers, tta=False)
            r = evaluate(probs, val, args.jobs)
            print(f"  val score {r['score']} | CF1 {r['cf1']} (P {r['precision']} R {r['recall']}) "
                  f"| APLS {r['apls']} | TOPO {r['topo']} | {r['head']} {r['high']}/{r['low']}", flush=True)
            with open(out / "history.jsonl", "a") as fh:
                fh.write(json.dumps(dict(epoch=epoch, loss=float(np.mean(losses)), **r)) + "\n")
            if r["score"] > best:
                best = r["score"]
                torch.save(dict(model=model.state_dict(), gsd=args.gsd, fold=args.fold,
                                epoch=epoch, val=r), out / "best.pth")
                print("  New best saved")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        gsd=args.gsd, fold=args.fold, epoch=epoch, best=best), out / "last.tmp")
        (out / "last.tmp").replace(last)
    print("Training Complete. Best validation score", best)


def _seed_worker(worker_id):
    import random
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    main()
