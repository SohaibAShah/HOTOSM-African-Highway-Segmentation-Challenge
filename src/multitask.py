"""
Multi-task road model on a common ground sample distance.

Training crops are composed on the fly from stitched TRAIN tiles (test tiles are never read).
Inference uses one tile at a time, centred on a blank canvas (no neighbour pixels).

Heads (channels): 0 Gaussian centreline, 1 road mask, 2 junction heatmap, 3-4 orientation (cos2t, sin2t).
"""
import math
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from shapely import from_wkt
from torch.utils.data import Dataset
from torchvision.models import swin_v2_b
from torchvision.ops import StochasticDepth

from src.mosaic import load_neighbours

TILE = 256
CANVAS = 512


def gt_lines(wkt: str) -> list:
    g = from_wkt(wkt)
    return [] if g.is_empty else [np.asarray(l.coords, np.float64)[:, :2] for l in getattr(g, "geoms", [g])]


def mosaic_layout(keep=None) -> dict:
    """tile id -> (group, column, row), walking the right/down neighbour links.
    With `keep`, only links between tiles in `keep` are followed, so no other tile affects the geometry."""
    ids, right, down = load_neighbours()
    inside = np.array([keep is None or i in keep for i in ids])
    adj = [[] for _ in ids]
    for arr, step in ((right, (1, 0)), (down, (0, 1))):
        for a in np.flatnonzero(arr >= 0):
            b = int(arr[a])
            if not (inside[a] and inside[b]):
                continue
            adj[a].append((b, step))
            adj[b].append((int(a), (-step[0], -step[1])))
    layout, group = {}, 0
    for start in range(len(ids)):
        if not inside[start] or ids[start] in layout:
            continue
        layout[ids[start]] = (group, 0, 0)
        stack = [start]
        while stack:
            a = stack.pop()
            _, x, y = layout[ids[a]]
            for b, (dx, dy) in adj[a]:
                if ids[b] not in layout:
                    layout[ids[b]] = (group, x + dx, y + dy)
                    stack.append(b)
        group += 1
    return layout


def junction_points(lines: list) -> list:
    """Vertices where three or more segments meet (vertices snapped to a 1 px grid)."""
    degree = {}
    for line in lines:
        keys = [tuple(np.round(p).astype(int)) for p in line]
        for a, b in zip(keys, keys[1:]):
            if a != b:
                degree.setdefault(a, set()).add(b)
                degree.setdefault(b, set()).add(a)
    return [np.array(k, float) for k, v in degree.items() if len(v) >= 3]


def render_targets(lines: list, size: int, gsd: float, sigma_m=1.3, road_m=4.0):
    """Targets from lines already expressed in output pixels. Returns (5, size, size) float32."""
    sigma = sigma_m / gsd
    width = max(1, int(round(road_m / gsd)))
    skel = np.zeros((size, size), np.uint8)
    mask = np.zeros((size, size), np.uint8)
    cos2 = np.zeros((size, size), np.float32)
    sin2 = np.zeros((size, size), np.float32)
    for line in lines:
        pts = np.round(line * 16).astype(np.int32)
        cv2.polylines(skel, [pts], False, 1, 1, cv2.LINE_8, 4)
        cv2.polylines(mask, [pts], False, 1, width, cv2.LINE_8, 4)
        for (a, b), p, q in zip(zip(line, line[1:]), pts, pts[1:]):
            t = math.atan2(b[1] - a[1], b[0] - a[0])
            p, q = (int(p[0]), int(p[1])), (int(q[0]), int(q[1]))
            cv2.line(cos2, p, q, math.cos(2 * t), width, cv2.LINE_8, 4)
            cv2.line(sin2, p, q, math.sin(2 * t), width, cv2.LINE_8, 4)
    centre = np.zeros((size, size), np.float32)
    if skel.any():
        centre = np.exp(-distance_transform_edt(skel == 0) ** 2 / (2 * sigma ** 2)).astype(np.float32)
    junction = np.zeros((size, size), np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for x, y in junction_points(lines):
        if -3 * sigma < x < size + 3 * sigma and -3 * sigma < y < size + 3 * sigma:
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
            junction = np.maximum(junction, g.astype(np.float32))
    return np.stack([centre, mask.astype(np.float32), junction, cos2, sin2])


@lru_cache(maxsize=2000)
def _read(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class MosaicCrops(Dataset):
    """Random CANVAS crops (at `gsd` m/px) from the training mosaics of the given tiles only."""

    def __init__(self, df: pd.DataFrame, image_dir, gsd=0.30, length=3000, single_prob=0.3):
        self.image_dir = Path(image_dir)
        self.gsd, self.length, self.single_prob = gsd, length, single_prob
        self.ids = list(df.ID)
        layout = mosaic_layout(keep=set(self.ids))
        self.mpp = dict(zip(df.ID, df.metres_per_pixel))
        self.lines = {i: gt_lines(w) for i, w in zip(df.ID, df.geometry)}
        self.cell = {i: layout[i] for i in self.ids}
        self.grid = {v: k for k, v in self.cell.items()}
        if len(self.grid) != len(self.cell):
            raise RuntimeError(f"{len(self.cell) - len(self.grid)} tiles share a mosaic position")
        # tiles with roads are drawn three times as often as empty ones
        w = np.array([3.0 if self.lines[i] else 1.0 for i in self.ids])
        self.weights = w / w.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        tid = self.ids[np.searchsorted(np.cumsum(self.weights), random.random())]
        group, col, row = self.cell[tid]
        single = random.random() < self.single_prob
        base = self.mpp[tid] / self.gsd

        if single:  # same framing as inference
            scale = base * random.uniform(0.9, 1.1)
            angle = random.choice((0, 90, 180, 270))
            centre = np.array([TILE / 2, TILE / 2]) + np.random.uniform(-16, 16, 2) / scale
        else:
            scale = base * random.uniform(0.75, 1.3)
            angle = random.uniform(0, 360)
            centre = np.random.uniform(0, TILE, 2)
        flip = -1.0 if random.random() < 0.5 else 1.0
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        A = scale * np.array([[c, -s], [s, c]]) @ np.diag([flip, 1.0])

        # compose the needed neighbourhood in native pixels, anchor tile at offset (0, 0)
        reach = 0 if single else int(math.ceil(CANVAS * 0.71 / scale / TILE))
        n = 2 * reach + 1
        canvas = np.zeros((n * TILE, n * TILE, 3), np.uint8)
        valid = np.zeros((n * TILE, n * TILE), np.uint8)
        lines = []
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                other = self.grid.get((group, col + dx, row + dy))
                if other is None:
                    continue
                y0, x0 = (dy + reach) * TILE, (dx + reach) * TILE
                canvas[y0:y0 + TILE, x0:x0 + TILE] = _read(str(self.image_dir / f"{other}.png"))
                valid[y0:y0 + TILE, x0:x0 + TILE] = 1
                lines += [l + (dx * TILE, dy * TILE) for l in self.lines[other]]

        # canvas pixel -> output pixel (continuous coordinates, pixel i covers [i, i+1))
        t = np.array([CANVAS / 2, CANVAS / 2]) - A @ (centre + reach * TILE)
        M = np.hstack([A, (t + A @ [0.5, 0.5] - 0.5)[:, None]])
        img = cv2.warpAffine(canvas, M, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR)
        val = cv2.warpAffine(valid, M, (CANVAS, CANVAS), flags=cv2.INTER_NEAREST)
        out_lines = [(l + reach * TILE) @ A.T + t - 0.5 for l in lines]
        target = render_targets(out_lines, CANVAS, self.gsd)

        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) * random.uniform(0.8, 1.25) + 0.5 + random.uniform(-0.1, 0.1)
        img *= np.random.uniform(0.9, 1.1, 3).astype(np.float32)
        img = np.clip(img, 0, 1) * val[..., None]
        return (torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32)),
                torch.from_numpy(target), torch.from_numpy(val[None].astype(np.float32)))


def tile_matrix(mpp: float, gsd: float) -> np.ndarray:
    """Native pixel index -> canvas pixel index for an isolated, centred tile (same transform as training)."""
    s = mpp / gsd
    shift = CANVAS / 2 - s * TILE / 2 + 0.5 * s - 0.5
    return np.array([[s, 0.0, shift], [0.0, s, shift]])


def tile_to_canvas(image_path, mpp: float, gsd: float):
    """One isolated tile resampled to `gsd` and centred on a blank canvas."""
    canvas = cv2.warpAffine(_read(str(image_path)), tile_matrix(mpp, gsd), (CANVAS, CANVAS), flags=cv2.INTER_LINEAR)
    return torch.from_numpy(canvas.transpose(2, 0, 1).astype(np.float32) / 255.0)


def canvas_to_tile(prob: np.ndarray, mpp: float, gsd: float) -> np.ndarray:
    """Resample a canvas-sized map back onto the native 256 px tile grid."""
    return cv2.warpAffine(prob, tile_matrix(mpp, gsd), (TILE, TILE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


class TileDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir, gsd: float):
        self.rows = list(zip(df.ID, df.metres_per_pixel))
        self.image_dir, self.gsd = Path(image_dir), gsd

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        tid, mpp = self.rows[i]
        return tile_to_canvas(self.image_dir / f"{tid}.png", mpp, self.gsd), mpp


class SwinFPN(nn.Module):
    """torchvision Swin-v2-B (SatlasPretrain layout) + FPN, five output channels at input resolution."""

    def __init__(self, satlas_weights=None, width=256, drop_path=0.3):
        super().__init__()
        self.backbone = swin_v2_b()
        # torchvision fixes the maximum drop-path rate at 0.5; rescale it to `drop_path`
        for module in self.backbone.modules():
            if isinstance(module, StochasticDepth):
                module.p *= drop_path / 0.5
        if satlas_weights:
            self.load_satlas(satlas_weights)
        self.backbone.norm = self.backbone.head = nn.Identity()
        chans = (128, 256, 512, 1024)
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in chans)
        self.smooth = nn.ModuleList(self._block(width, width // 2) for _ in chans)
        self.fuse = self._block(width * 2, width // 2)
        self.up1 = self._block(width // 2, 64)
        self.up2 = self._block(64, 32)
        self.head = nn.Conv2d(32, 5, 3, padding=1)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[:3] = -3.0  # roads are rare

    @staticmethod
    def _block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(16, o), nn.GELU())

    def load_satlas(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        prefix = "backbone.backbone."
        sd = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        bad = [k for k in missing if k.startswith("features.")]
        if not sd or bad or unexpected:
            raise RuntimeError(f"SatlasPretrain weights did not match: {len(sd)} keys, "
                               f"missing {bad[:5]}, unexpected {unexpected[:5]}")
        print(f"loaded {len(sd)} SatlasPretrain backbone tensors from {path}")

    def forward(self, x):
        size = x.shape[-2:]
        feats = []
        for i, layer in enumerate(self.backbone.features):
            x = layer(x)
            if i in (1, 3, 5, 7):
                feats.append(x.permute(0, 3, 1, 2).contiguous())
        p = [lat(f) for lat, f in zip(self.lateral, feats)]
        for i in range(2, -1, -1):
            p[i] = p[i] + F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="nearest")
        top = p[0].shape[-2:]
        y = torch.cat([F.interpolate(s(f), size=top, mode="bilinear", align_corners=False)
                       for s, f in zip(self.smooth, p)], 1)
        y = self.fuse(y)
        y = self.up1(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = self.up2(F.interpolate(y, size=size, mode="bilinear", align_corners=False))
        return self.head(y)


def _dice(p, t, v):
    p, t = p * v, t * v
    inter = (p * t).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)).mean()


def _soft_skeleton(x, iterations=8):
    def erode(a):
        return torch.min(-F.max_pool2d(-a, (3, 1), 1, (1, 0)), -F.max_pool2d(-a, (1, 3), 1, (0, 1)))

    def opening(a):
        return F.max_pool2d(erode(a), 3, 1, 1)

    skel = F.relu(x - opening(x))
    for _ in range(iterations):
        x = erode(x)
        skel = skel + (1 - skel) * F.relu(x - opening(x))
    return skel


def _cldice(p, t, v):
    p, t = p * v, t * v
    sp, st = _soft_skeleton(p), _soft_skeleton(t)
    prec = ((sp * t).sum((1, 2, 3)) + 1) / (sp.sum((1, 2, 3)) + 1)
    sens = ((st * p).sum((1, 2, 3)) + 1) / (st.sum((1, 2, 3)) + 1)
    return (1 - 2 * prec * sens / (prec + sens)).mean()


def _focal_bce(logit, t, v, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction="none")
    weight = (torch.sigmoid(logit) - t).abs() ** gamma
    # normalise by positive mass, with a floor so crops with no positives cannot blow up the loss
    return (bce * weight * v).sum() / ((t * v).sum() + 0.002 * v.sum() + 1)


def multitask_loss(out, target, valid, w_cldice=0.3, w_junction=0.5, w_orient=0.5):
    out = out.float()
    prob = torch.sigmoid(out[:, :3])
    centre, mask, junction = target[:, 0:1], target[:, 1:2], target[:, 2:3]
    bce = (F.binary_cross_entropy_with_logits(out[:, 1:2], mask, reduction="none") * valid).sum() / (valid.sum() + 1)
    parts = {
        "centre": _focal_bce(out[:, 0:1], centre, valid) + _dice(prob[:, 0:1], centre, valid),
        "mask": bce + _dice(prob[:, 1:2], mask, valid),
        "cldice": _cldice(prob[:, 1:2], mask, valid),
        "junction": _focal_bce(out[:, 2:3], junction, valid),
        "orient": ((torch.tanh(out[:, 3:5]) - target[:, 3:5]).abs() * mask * valid).sum()
                  / ((mask * valid).sum() * 2 + 1),
    }
    total = (parts["centre"] + parts["mask"] + w_cldice * parts["cldice"]
             + w_junction * parts["junction"] + w_orient * parts["orient"])
    return total, {k: float(v.detach()) for k, v in parts.items()}


@torch.no_grad()
def predict_tiles(model, df, image_dir, gsd, device, batch_size=8, workers=2, tta=True):
    """Per-tile probabilities (n, 2, 256, 256): channel 0 centreline, 1 road mask. Native tile pixels."""
    from torch.utils.data import DataLoader
    model.eval()
    out = np.zeros((len(df), 2, TILE, TILE), np.float16)
    loader = DataLoader(TileDataset(df, image_dir, gsd), batch_size=batch_size, num_workers=workers)
    k = 0
    for x, mpps in loader:
        x = x.to(device)
        flips = [(), (2,), (3,), (2, 3)] if tta else [()]
        prob = 0
        for dims in flips:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                y = model(torch.flip(x, dims) if dims else x)
            y = torch.sigmoid(y[:, :2].float())
            prob = prob + (torch.flip(y, dims) if dims else y)
        prob = (prob / len(flips)).cpu().numpy()
        for j in range(len(x)):
            for c in range(2):
                out[k, c] = canvas_to_tile(prob[j, c], float(mpps[j]), gsd)
            k += 1
    return out
