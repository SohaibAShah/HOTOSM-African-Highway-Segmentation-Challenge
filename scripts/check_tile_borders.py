#!/usr/bin/env python3
"""Diagnostic only: do any tiles continue into each other? Compares every right edge with every left
edge and every bottom edge with every top edge. A real neighbour differs about as little as two adjacent
pixel columns inside one tile, and clearly less than the second-best candidate."""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image


def edges(i):
    a = np.asarray(Image.open(f"data/raw/images/{i}.png").convert("RGB"), np.float32)
    inner = (np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean()) / 2
    return a[:, 0], a[:, -1], a[0], a[-1], inner


def main():
    tr, te = pd.read_csv("data/raw/Train.csv"), pd.read_csv("data/raw/Test.csv")
    ids = list(tr.ID) + list(te.ID)
    split = np.array(["train"] * len(tr) + ["test"] * len(te))
    with Pool(3) as p:
        out = p.map(edges, ids, chunksize=64)
    inner = np.array([o[4] for o in out])
    left, right, top, bottom = (np.stack([o[k] for o in out]).reshape(len(ids), -1) for k in range(4))
    print("typical difference between adjacent pixel lines inside a tile:", np.percentile(inner, [10, 50, 90]).round(1))
    for name, a, b in (("right->left", right, left), ("bottom->top", bottom, top)):
        bb = (b ** 2).sum(1)
        best, ratio, who = [], [], []
        for s in range(0, len(ids), 1000):
            x = a[s:s + 1000]
            d = (x ** 2).sum(1)[:, None] + bb[None] - 2 * x @ b.T
            d[np.arange(len(x)), np.arange(s, s + len(x))] = np.inf
            two = np.argpartition(d, 2, axis=1)[:, :2]
            l1 = np.abs(x[:, None] - b[two]).mean(2)
            order = np.argsort(l1, axis=1)
            l1 = np.take_along_axis(l1, order, 1)
            two = np.take_along_axis(two, order, 1)
            best += list(l1[:, 0])
            ratio += list(l1[:, 0] / np.maximum(l1[:, 1], 1e-6))
            who += list(two[:, 0])
        best, ratio, who = map(np.array, (best, ratio, who))
        strong = (ratio < 0.7) & (best < 1.5 * inner)
        print(f"{name}: best-match difference percentiles 1/10/50: {np.percentile(best, [1, 10, 50]).round(1)}; "
              f"clear neighbours: {strong.sum()} of {len(ids)}")
        pairs = pd.Series([f"{split[i]}->{split[who[i]]}" for i in np.flatnonzero(strong)]).value_counts()
        print("   by split:", pairs.to_dict())


if __name__ == "__main__":
    main()
