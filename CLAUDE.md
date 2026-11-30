# Project Instructions: HOTOSM African Highway Segmentation Challenge

> Read `HANDOFF.md` first (current status, ledger gaps, next steps).

## Competition Overview
- **Competition**: [HOTOSM African Highway Segmentation Challenge](https://zindi.world/competitions/hotosm-african-highway-segmentation)
- **Host**: Humanitarian OpenStreetMap Team (HOT) & Zindi
- **Timeline**: 17 Nov 2026 – 13 Dec 2026 (Reveal: 14 Dec 2026)
- **Prize Pool**: $2,500 USD (1st: $1,200 | 2nd: $800 | 3rd: $500) + 3,000 Zindi Points
- **Goal**: Detect and map road networks (highways) from high-resolution satellite/aerial image tiles (256x256 px) across African cities (Freetown, Nairobi, Stellenbosch in train; unseen out-of-distribution regions in test) to feed into HOT's open-source `fAIr` tool.

---

## High-Priority Constraints & Rules
- **Submission Limit**: Max **3 submissions per day** | Max **80 submissions total**.
- **Split**: 28% Public Leaderboard | 72% Private Leaderboard.
- **External Data**: Allowed (e.g. SpaceNet 3 Roads, SROADEX, OpenAerialMap, HOT datasets) provided source and open license (CC0, CC BY, CC BY-SA) are disclosed.
- **Pretrained Models**: Open-source pretrained models allowed (ImageNet, Cityscapes, SpaceNet backbones).
- **AutoML**: Strictly forbidden.

---

## Evaluation Metrics (Weighted Multimetric Score, 0 to 1)
Leaderboard score is a weighted combination of three metrics assessing both pixel-level accuracy and network topology:
1. **Buffered Centreline F1 (Micro) — 50% Weight**:
   - Compares predicted road centrelines against reference centrelines within a **1-metre buffer** (converted to pixel tolerance using `metres_per_pixel`).
   - Precision: proportion of predicted centreline pixels within 1m of reference.
   - Recall: proportion of reference centreline pixels within 1m of predicted.
   - Pooled across the evaluation split before F1 calculation.
2. **Average Path Length Similarity (APLS) — 30% Weight**:
   - Compares shortest path routing lengths between nodes in the ground-truth vs. predicted road networks.
   - Penalizes disconnected road fragments, dead ends, and spurious branches.
3. **TOPO F1 — 20% Weight**:
   - Measures local network reachability and connectivity from corresponding seed points.

---

## Submission Format Specification
- File format: CSV (`submission.csv` or zipped CSV if needed).
- Columns (strict order):
  ```csv
  ID,geometry,metres_per_pixel
  ID_000001,"MULTILINESTRING ((12 40, 48 42), (48 42, 72 64))",
  ID_000002,MULTILINESTRING EMPTY,
  ```
- **Rules**:
  1. `ID`: Exactly matches `Test.csv` (4,548 test tiles).
  2. `geometry`: 2D Well-Known Text (WKT) `MULTILINESTRING`, even for a single line segment.
  3. `metres_per_pixel`: **Leave blank** (ends with comma `,`). The scorer automatically matches `metres_per_pixel` from ground truth.
  4. Empty prediction: Must be exactly `MULTILINESTRING EMPTY`.
  5. Coordinate system: Tile pixel coordinates with `(0, 0)` at top-left corner, x increasing right ($[0, 255]$), y increasing downwards ($[0, 255]$).

---

## Pre-Submission Verification Protocol
Before proposing or uploading ANY submission to Zindi:
1. Run `python scripts/verify_submission.py submissions/<submission_name>.csv data/raw/Test.csv`.
2. Ensure:
   - Exactly 4,548 rows matching `Test.csv` IDs in order.
   - 0 syntax errors in WKT `MULTILINESTRING` or `MULTILINESTRING EMPTY`.
   - All coordinates fall within the `[0, 256]` image bounds.
   - `metres_per_pixel` column is empty for all rows.
   - 0 missing/NaN values.
3. Export copy directly to Windows Downloads (`C:\Users\ASUS\Downloads\...`) for seamless browser submission.
4. Record submission in `DAILY_SUBMISSION_LOG.md`.
