"""
Evaluation metrics for HOTOSM African Highway Segmentation Challenge.

1. Buffered Centreline F1 (Micro) (50% weight):
   - Tolerance buffer: 1 metre (in pixels = 1.0 / metres_per_pixel).
   - Precision: fraction of predicted centreline pixels within buffer of reference centreline.
   - Recall: fraction of reference centreline pixels within buffer of predicted centreline.
   - Micro-pooled across the entire dataset.

2. APLS (Average Path Length Similarity) (30% weight):
   - Compares shortest paths in ground truth vs predicted graphs.

3. TOPO F1 (20% weight):
   - Measures local connectivity and topology preservation.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiLineString
from src.utils import wkt_to_raster_mask, parse_wkt_geometry

def compute_buffered_centreline_stats(
    pred_geom_str: str,
    target_geom_str: str,
    metres_per_pixel: float,
    buffer_metres: float = 1.0,
    height: int = 256,
    width: int = 256
) -> dict:
    """
    Computes true positive, false positive, and false negative pixel counts
    for a single tile using a 1-meter ground distance buffer.
    """
    # 1. Rasterize centrelines to 1-pixel wide masks
    pred_mask = wkt_to_raster_mask(pred_geom_str, height, width, line_thickness=1) > 0
    gt_mask = wkt_to_raster_mask(target_geom_str, height, width, line_thickness=1) > 0

    pred_pixels = pred_mask.sum()
    gt_pixels = gt_mask.sum()

    if pred_pixels == 0 and gt_pixels == 0:
        return {"tp_pred": 0, "total_pred": 0, "tp_gt": 0, "total_gt": 0}

    # Tolerance radius in pixels
    pixel_buffer = buffer_metres / max(metres_per_pixel, 1e-4)

    # 2. Precision: predicted pixels within buffer of GT
    if gt_pixels > 0:
        dist_to_gt = distance_transform_edt(~gt_mask)
        tp_pred = np.sum(pred_mask & (dist_to_gt <= pixel_buffer))
    else:
        tp_pred = 0

    # 3. Recall: GT pixels within buffer of predicted
    if pred_pixels > 0:
        dist_to_pred = distance_transform_edt(~pred_mask)
        tp_gt = np.sum(gt_mask & (dist_to_pred <= pixel_buffer))
    else:
        tp_gt = 0

    return {
        "tp_pred": int(tp_pred),
        "total_pred": int(pred_pixels),
        "tp_gt": int(tp_gt),
        "total_gt": int(gt_pixels)
    }

def compute_micro_buffered_f1(stats_list: list) -> dict:
    """
    Aggregates statistics across all tiles to compute dataset-wide micro Buffered Centreline F1.
    """
    sum_tp_pred = sum(s["tp_pred"] for s in stats_list)
    sum_total_pred = sum(s["total_pred"] for s in stats_list)
    sum_tp_gt = sum(s["tp_gt"] for s in stats_list)
    sum_total_gt = sum(s["total_gt"] for s in stats_list)

    precision = sum_tp_pred / sum_total_pred if sum_total_pred > 0 else 1.0 if sum_total_gt == 0 else 0.0
    recall = sum_tp_gt / sum_total_gt if sum_total_gt > 0 else 1.0 if sum_total_pred == 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return {
        "buffered_f1": f1,
        "precision": precision,
        "recall": recall,
        "total_pred_pixels": sum_total_pred,
        "total_gt_pixels": sum_total_gt
    }
