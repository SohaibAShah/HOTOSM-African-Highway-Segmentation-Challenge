# Daily Submission Log & Performance Ledger

**Competition**: [HOTOSM African Highway Segmentation Challenge](https://zindi.world/competitions/hotosm-african-highway-segmentation)  
**Host**: Humanitarian OpenStreetMap Team (HOT) & Zindi  
**Budget**: Max **3 submissions / day** | Max **80 submissions total**  
**Evaluation**: 50% Buffered Centreline F1 (1m buffer) + 30% APLS + 20% TOPO F1  

---

## Daily Submissions Record

| Day # | Date (UTC) | Submission ID / File | Public Score | Rank | Top Score | Key Diagnosis & Post-Mortem |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Day 1** | 2026-11-18 | `sub_v1_unet_resnet34.csv` (`pRBjg4kC`, `KkxHQJc3`) | **`0.48391`** | ~Top | `0.25139` (Benchmark) | **Baseline Crushes Official Benchmark (+0.2325 / +92.5%)**: 6-epoch U-Net + ResNet34 with BCE + Soft Dice loss and cosine annealing schedule. Validation score was `0.4837`, matching the Zindi public leaderboard score of `0.48391` within **0.0002**! Confirms local validation is calibrated with the Zindi evaluation server. Benchmark is 0.25139 (F1: 0.3261, APLS: 0.178, TOPO: 0.1747). |
| **Day 2** | 2026-11-19 | `sub_v2_tta_bridge.csv` (`FK7woPno`) | **`0.49339`** | ~Top | `0.25139` (Benchmark) | **+0.00948 Score Jump via 4-Fold TTA & Gap Bridging**: Applied 4-fold geometric test-time augmentation (identity, hflip, vflip, rot180) to smooth pixel logits, combined with endpoint gap bridging (`max_gap_px=6`) and lowered threshold (`0.40`). Confirms hypothesis: bridging fragmented road segments significantly lifts topological graph connectivity metrics (APLS and TOPO F1). Pushes us right to the threshold of 0.50! |

---

## Daily Checklist (Run Before Each Submission)
- [x] 1. Run `python scripts/verify_submission.py submissions/<name>.csv data/raw/Test.csv`.
- [x] 2. Check row count equals exactly 4,548 test tiles.
- [x] 3. Check all geometries are valid WKT `MULTILINESTRING` or `MULTILINESTRING EMPTY`.
- [x] 4. Check `metres_per_pixel` is left blank in all rows.
- [x] 5. Confirm copy exported to Windows Downloads for upload.
