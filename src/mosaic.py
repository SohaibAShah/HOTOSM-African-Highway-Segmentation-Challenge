"""Tile adjacency groups ("mosaics") from data/processed/tile_neighbours.npz."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

NEIGHBOURS = Path(__file__).resolve().parent.parent / "data/processed/tile_neighbours.npz"


def load_neighbours(path=NEIGHBOURS):
    z = np.load(path)
    return [str(x) for x in z["ids"]], z["right"], z["down"]


def components(path=NEIGHBOURS) -> dict:
    """tile id -> component number. Unlinked tiles are their own component."""
    ids, right, down = load_neighbours(path)
    n = len(ids)
    i = np.concatenate([np.flatnonzero(right >= 0), np.flatnonzero(down >= 0)])
    j = np.concatenate([right[right >= 0], down[down >= 0]])
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, lab = connected_components(graph, directed=False)
    return dict(zip(ids, lab.tolist()))
