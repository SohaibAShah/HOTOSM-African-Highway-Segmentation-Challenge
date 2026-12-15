# HANDOFF — HOTOSM African Highway Segmentation Challenge (updated 2026-11-27)

Path: `/home/syed/PhD/Zindi_Competitions/Zindi_HOTSOM`. This is the real folder, formerly `Zindigi_HOTSOM`. Both `/home/syed/PhD/Zindi_HOTSOM` and `/home/syed/PhD/Zindigi_HOTSOM` are symlinks to it.
Read `CLAUDE.md` (rules) and `DAILY_SUBMISSION_LOG.md` (the full ledger) too.

## Challenge

- **Page:** https://zindi.world/competitions/hotosm-african-highway-segmentation
- **Deadline:** 2026-12-13 (reveal 12-14). This is the most urgent competition.
- **Task:** road centrelines from imagery tiles, submitted as WKT `MULTILINESTRING` per tile (4,548 test tiles; `metres_per_pixel` left blank).
- **Metric:** 0.5 × buffered centreline F1 (1 m buffer) + 0.3 × APLS + 0.2 × TOPO F1.
- **Limits:** 3 submissions a day, 80 in total.

## Where things stand

| File | Public score | Rank |
|---|---|---|
| `sub_v19_bhc_hyst44_25.csv` (best, 11-30) | **0.55512** | 122 |
| `sub_v18_udfabhh_hyst44_25.csv` | 0.55472 | 117 |
| `sub_v17_udfabhh_th032.csv` | 0.55252 | 124 |
| `sub_v15_udfab4_th032.csv` | 0.54628 | 126 |
| `sub_v14_udf_aug80_th032.csv` | 0.54213 | 130 |
| `sub_v9_unetpp_plain40.csv` | 0.53891 | 119 |
| `sub_v5_tri_ensemble_opt.csv` | 0.51649 | — |
| `sub_v6_quad_ensemble.csv` | 0.51605 | — |
| `sub_v7_penta_ensemble.csv` | 0.51481 | — |
| `sub_v8_quad_opt_topo.csv` (`3swQ3TZ9`) | 0.51409 | — |

- **v5:** U-Net + U-Net++ + DeepLabV3+, threshold 0.32, gap-bridging MaxGap = 10 px.
- **v7:** added a SegFormer MiT-B2.
- **v8:** 4 strongest 10-epoch models plus T-junction snapping. Built 2026-11-24 with a WKT fix (`scripts/fix_wkt_format.py`). Scored 0.51409, below v5: the T-junction snapping and spur pruning did not help.
- **Top public score: 0.62394.** The gap to the top is about 0.11, which is large. Adding more ensemble members has stopped helping (v6 and v7 score below v5).
- **Checkpoints:** `configs/checkpoints/` (e.g. `best_Unet_mit_b2.pth`).
- **Git:** work up to 11-30 committed on branch `wip/scorer-ensembles-hires` (not merged into main).

## Session 2026-11-25/26 — local full scorer + long retrain

- **Leaderboard 2026-11-25:** we are rank 118 (best still v5 0.51649, 9 subs). #1 = 0.63324 (F1 0.6165, APLS 0.6309, TOPO 0.6786). v8 scored 0.51409 (recorded 11-26).
- **Local full scorer:** `src/topo_metrics.py` (F1 + APLS + TOPO re-implementations, per-tile, empty/empty=1). Good for *ranking* variants; absolute APLS/TOPO are more lenient than Zindi (v5 local 0.58/0.64 vs LB 0.51/0.46).
- **Val prob cache:** `scripts/cache_val_probs.py` → `data/processed/val_probs_<name>.npz` (same seed-42 15% split as train.py). Tuner: `scripts/tune_postproc_full.py --probs ... --grid key=v1,v2`.
- **Findings (local score):** v5 ensemble 0.5496 (th 0.32) / 0.5508 best; old single U-Net++ 0.5504 → ensembling adds ~nothing. Border extension (`border_extend_px` in `mask_to_wkt_multilinestring`) ±0.001 → no gain. Threshold 0.28–0.40 flat. Post-processing is not the lever; model quality is.
- **cldice40 DONE (11-26, NEGATIVE):** U-Net++ R34, 40 ep, clDice 0.5, select-by dice (crashed once at ep31 with a WSL CUDA "unknown error", resumed OK). Best ep35, val Dice 0.4401. Local full score **0.5349** (th 0.45; flat 0.533–0.535 over th 0.24–0.50) vs old 10-ep U-Net++ **0.5495** at th 0.32. Worse on every component: F1 0.474 vs 0.496, APLS 0.575 vs 0.581, TOPO 0.626 vs 0.636. Results in `logs/tune_cldice40.jsonl`. Not yet known whether clDice or dice-based selection is to blame (old model was selected by score).
- **plain40 DONE (11-26, POSITIVE):** `train.py --arch UnetPlusPlus --encoder resnet34 --epochs 40 --batch-size 16 --run-name plain40 --select-by f1` (no clDice), ~2 min/epoch, best ep33 (buffered F1 0.5169). Local full score **0.5634** at th 0.32 (0.5644 at 0.45; flat) vs old 0.5495: F1 0.504 vs 0.496, APLS 0.604 vs 0.581, TOPO 0.651 vs 0.636. `last_` (ep40) 0.561. **Conclusion: longer training helps; clDice was what hurt cldice40.**
- **v9 SUBMITTED (`oVYW5fda`): LB 0.53891, new best, rank 119, 10/80 subs.** F1 0.5543, APLS 0.5314, TOPO 0.5117. `submissions/sub_v9_unetpp_plain40.csv`, built with `scripts/probs_to_submission.py`. Local 0.5634, so local-to-LB offset -0.0245. #1 BlackOrange 0.63482 (F1 0.6174, APLS 0.634, TOPO 0.6796). Final selections ticked on Zindi: v9 and v5.
- **`best_UnetPlusPlus_efficientnet-b4.pth` (11-19) is a failed run** (epoch 5, train score 0.059; local score 0.04). Ignore it / delete it.

## 11-27: three-model ensemble (v10)

- All 40-ep runs, local full score: U-Net++ 0.5644, FPN (Colab) 0.5626, DeepLabV3+ (stopped at ep35, best ep31) 0.5568. Equal-weight U+D+F: **0.5674** @th0.45 (0.5646 @0.32).
- `submissions/sub_v10_p40_udf_th045.csv` built, verified, in Windows Downloads. **LB 0.53292 (`r9Yw8A5T`)**, below v9: F1 0.5570, APLS 0.5308, TOPO 0.4759 (v9 0.5117). 11/80 subs. Do not trust local TOPO for threshold selection; use th 0.32 or lower.
- **v11 (`Lcg7fzSw`, same ensemble, th 0.32): LB 0.53761** (F1 0.5558, APLS 0.5335, TOPO 0.4983). Best is still v9 0.53891. 12/80 subs. **v12 (`g4JmFoGy`, `sub_v12_p40_udf_th022.csv`, th 0.22): LB 0.53755**, flat vs v11 (th 0.32), so threshold tuning is exhausted; work on model quality / line extraction. 13/80 subs.
- Inference stalls (100+ s/it) when other projects fill the 6 GB GPU; it recovers once memory frees.

## 11-27: line-extraction diagnosis (local val, 1087 tiles)

Scripts: `scripts/diagnose_extraction.py`, `scripts/diagnose_errors.py`; logs `logs/diagnose_*.log`. Same pattern for U-Net++ plain40 (numbers below, baseline 0.5634) and U+D+F.

- **Extraction is not the bottleneck:** true centrelines drawn as masks (thickness 3/5/7) -> extraction scores 0.976-0.980 (F1 0.998, APLS 0.94, TOPO 0.99).
- **Empty/non-empty tiles:** 80 missed (7.4%), 44 false (4.0%), both score 0 on APLS/TOPO. Perfect decision (uses truth) = +0.083. No simple rule recovers it: min predicted length 5-15 m is within +-0.003; retry at th 0.15/0.05 is worse.
- **Position:** F1 0.504 at 1 m, 0.692 at 2 m, 0.769 at 3 m, 0.820 at 5 m. Cause (model imprecision vs label offset) not established.
- **Gap filling upper bound (uses truth):** <=5 m +0.012, <=10 m +0.018, <=20 m +0.029, any length +0.056. Dropping false lines: +0.049.
- **Conclusion:** gains must come from the model, not post-processing. Local APLS/TOPO are lenient vs LB, so treat sizes as indicative. This supersedes the "probably vectorisation" guess in Next steps.

## 11-27: aug40 run (queued)

U-Net++ R34, 40 ep, `train.py --aug strong` (`get_strong_train_transforms`: scale 0.6-1.5, blur/downscale, noise, stronger colour), otherwise same as plain40. `scripts/train_aug40_when_free.sh` (started detached 07:05 UTC) waits for 10 min of idle GPU, then trains; log `logs/train_aug40.log`; checkpoint `best_UnetPlusPlus_resnet34_aug40.pth`. It was waiting because a Financial_Stress job held the GPU. Compare with plain40 (local 0.5634; LB 0.53891). Does not survive a WSL restart (rerun the script).

**aug40 DONE:** 40/40 epochs, no crash, best ep40 (quick F1 0.5126 vs plain40 0.5169). Full local score at th 0.32: aug40 **0.5572** (F1 0.5016, APLS 0.5935, TOPO 0.6417) vs plain40 0.5634; U+aug40 0.5602; U+D+F+aug40 0.5654 (U+D+F 0.5646). So no local gain alone; the unseen-region effect is untested (test predictions not built). CPU val inference took 75 min.

**v13** `submissions/sub_v13_unetpp_aug40.csv` (aug40 alone, th 0.32) (`LVUtS4LF`): **LB 0.53732** (F1 0.5531, APLS 0.5279, TOPO 0.5120), vs v9 0.53891: about level, no clear benefit from strong augmentation at 40 epochs. 14/80 subs.

## aug80 run (Colab, DONE 11-28)

U-Net++ R34, strong aug, 80 epochs on Colab Pro T4 (notebook `hotosm_aug80_colab.ipynb`, has a final `runtime.unassign()` cell; no active sessions afterwards). 80/80 epochs, best ep56 (quick F1 0.5184, plain40 0.5169). Checkpoint in `configs/checkpoints/best_UnetPlusPlus_resnet34_aug80.pth`. Full local score at th 0.32: aug80 **0.5570** (F1 0.5045, APLS 0.5896, TOPO 0.6392) vs plain40 0.5634, aug40 0.5572; U+aug80 0.5625; U+D+F+aug80 0.5663 (U+D+F 0.5646; 0.5682 at th 0.45, but LB disliked 0.45). **Conclusion: doubling epochs did not help strong aug.** Test predictions not built.


**v14** `submissions/sub_v14_udf_aug80_th032.csv` (equal-weight U+D+F+aug80, th 0.32; local 0.5663) (`AgcKkCcq`): **LB 0.54213, new best** (F1 0.5590, APLS 0.5343, TOPO 0.5117), rank 130, 15/80 subs. #1 Modar18224 0.64722. Final selections: v14 (ticked) + v9.

## b4_40 run (prepared 11-28)

U-Net++ EfficientNet-B4, 40 ep, base aug, BCE+Dice; Drive notebook `hotosm_b4_colab.ipynb` (disconnects runtime at end); user starts it. Output `hotosm_ckpts/best_UnetPlusPlus_efficientnet-b4_b4_40.pth`. Local 120-iteration smoke test learned normally (loss 0.76 -> 0.46); the old failed B4 checkpoint used clDice. v9 + v14 confirmed as final selections.

## b4_40 results (Colab done 11-28)

Checkpoint in `configs/checkpoints/` (MD5 matches Drive); best epoch 20, quick F1 0.5296 (plain40 U 0.5169, aug80 0.5184); fell to 0.5037 by epoch 40. Colab showed 0 active sessions afterwards.
Local val (1087 tiles), full score at th 0.32 / 0.45; equal weights, U/D/F = plain40, A = aug80; log `logs/score_b4.jsonl`:

| mix | 0.32 | 0.45 |
|---|---|---|
| B4 alone | 0.5672 | 0.5678 |
| U+B4 | 0.5713 | 0.5712 |
| UDF+B4 | 0.5692 | 0.5719 |
| UDF+A+B4 | 0.5712 | 0.5704 |
| DF+A+B4 | 0.5696 | 0.5718 |
| UDF+A+B4x2 | 0.5714 | 0.5741 |
| (v14: UDF+A) | 0.5663 | - |

Differences among B4 mixes are small; local scorer is not reliable for threshold choice. **v15** `submissions/sub_v15_udfab4_th032.csv` (equal UDF+A+B4, th 0.32; local 0.5712) (`MdXWbo75`, file match inferred from timing): **LB 0.54628, new best** (F1 0.5629, APLS 0.5415, TOPO 0.5119), rank 126; #1 Modar18224 0.64722. 17/80 used incl. `5DZvkg5m` (later 0.54628, likely v15 again). Ticked at that time: v14 and v9; `MdXWbo75` not ticked.

## b4_384 run (prepared 11-29)

Same as b4_40 except `--input-scale 1.5` (new: model enlarges tiles to 384 px, returns 256 px logits; loss, metrics, post-processing unchanged), 30 epochs, batch 12. Drive: `hotosm_b4_384_colab.ipynb` + `hotosm_code_hires.zip` (+ existing data bundle). Output `hotosm_ckpts/best_UnetPlusPlus_efficientnet-b4_b4_384.pth`. Local smoke (200 rows, batch 2, 2 ep): loss 0.60 to 0.47, reload via `load_model` OK, peak 1.3 GB. Not started. Only `load_model` in `generate_ensemble_submission.py` reads `input_scale`; other older scripts that build the model directly would ignore it.

**v16** `submissions/sub_v16_b4_baseline_th032.csv` (B4 alone, th 0.32, local 0.5672): baseline to compare the 384 px model against; built 11-29, verified, in Downloads, not uploaded. User said the 384 run is running (11-29); no b4_384 files visible in Drive at 15:18 UTC.

**v16 result** (`r8dXdXyB`, inferred): LB 0.53006 (F1 0.5477, APLS 0.5301, TOPO 0.4859), 18/80. B4 alone has local-to-LB gap 0.037 (v9 single U-Net++ and ensembles about 0.025), so judge the 384 model mainly inside blends. Ticked now: `5DZvkg5m` (v15 score) and `AgcKkCcq` (v14). 384 run: Drive notebook at 11-29 ~23:26 UTC showed the training cell started, no epoch yet.

## b4_384 results (Colab done 11-30)

Best epoch 28 of 30, quick F1 0.5362 (b4_40 0.5296). Checkpoint in `configs/checkpoints/` (MD5 matches Drive); Colab showed 0 active sessions. Local val full score, th 0.32 / 0.45 (`logs/score_b4_384.jsonl`); H = b4_384, B = b4_40, equal weights (HH = double):

| mix | 0.32 | 0.45 |
|---|---|---|
| H | 0.5728 | 0.5748 |
| B+H | 0.5764 | 0.5774 |
| UDFA+H | 0.5743 | 0.5716 |
| UDFAB+H | 0.5744 | 0.5741 |
| UDFAB+HH | 0.5770 | 0.5758 |
| (v15 UDFAB) | 0.5712 | 0.5704 |

**v17** `submissions/sub_v17_udfabhh_th032.csv` = UDFAB+HH at th 0.32: built, verified, in Downloads, not uploaded (11-30 04:03 UTC). B+H is close but B4 alone transferred worse to LB (v16 gap 0.037).

## Data check against an external review (11-30)

- `metres_per_pixel` train: 0.2477/0.2478 = 106, 0.2953/0.2954 = 6996 (96.5%), 0.2985 = 144; test: 158, 4185 (92%), 205. No city column. Values match Web Mercator zoom-19 scale at Stellenbosch / Freetown / Nairobi latitudes (inferred city mapping).
- Test uses the same scales with similar mean colour per group; ATTRIBUTION.txt says "spatial split". So no evidence of unseen cities in test. City hold-out CV is impractical (holding out Freetown leaves 250 tiles); GSD normalisation has little to act on.
- Local scorer already pools F1 (micro). It does count empty/empty APLS and TOPO as 1; official handling unverified. On v11 val preds, dropping both-empty tiles gives APLS ~0.505, TOPO ~0.566 (with: 0.603, 0.652; LB 0.534, 0.498).
- The public source dataset named in ATTRIBUTION.txt may contain test-tile labels: do not use it.

## v17 result and second round of checks (11-30)

- v17 (`2qEz66kA`, inferred): **LB 0.55252, new best** (F1 0.5692, APLS 0.5488, TOPO 0.5164), rank 124/536, 19/80. Ticked: `2qEz66kA` and `5DZvkg5m`. #1 Modar18224 0.64722 (F1 0.6358, APLS 0.6572, TOPO 0.6608).
- Per-city local val (v17 probs, th 0.32): Freetown n=1054 0.576; Stellenbosch n=16 0.588; Nairobi n=17 0.598 (wide CIs). Road tiles only: Freetown 0.543 (n=796), other two 0.593 (n=33). No sign the small cities are weaker; reweighting to the test mix changes 0.5770 to 0.5775.
- Training masks: fixed 5 px for all cities (`train.py` mask_thickness=5; `masks_thick5`).
- WKT junctions: 1285 skeleton components = 1285 WKT components (exact shared vertices), no tile differs. 18 of 2983 dangling ends lie within 3 px of another line.
- Not yet done: hysteresis, probability-gated bridging, tile empty/non-empty classifier, 8-fold TTA, GT overlay audit.

## Hysteresis and tile-gate tests (11-30, v17 val probs, 5-fold selection)

`scripts/test_gate_hysteresis.py`, log `logs/gate_hysteresis_udfabhh.log`. Scores: all / no-ee (both-empty tiles excluded from APLS, TOPO).
- Baseline 0.32: 0.5770 / 0.5308 (121 of 1087 tiles wrong road/empty).
- Hysteresis high 0.44, low 0.25: 0.5816 / 0.5341; cross-selected 0.5807-0.5816 / 0.5330-0.5341. Most of the gain is from the 0.44 seed (low 0.32: 0.5807 / 0.5330). Empty tiles 28.1% to 30.1%.
- Tile classifier gate: no better at the road/empty decision (logreg wrong 124, GBDT 126); gate gain +0.002 (all), about 0 (no-ee). Not worth pursuing in this form.
- Caution: on UDF, "all" scorer preferred th 0.45 (+0.0028) but LB fell 0.0047 vs 0.32; "no-ee" showed it flat (-0.0001). Hysteresis needs an LB check.
- **v18** `submissions/sub_v18_udfabhh_hyst44_25.csv` = v17 probs with hysteresis 0.44/0.25 (`probs_to_submission.py --hysteresis 0.44 0.25`; val via builder 0.5816): built, verified, in Downloads, not uploaded (11-30 05:27 UTC).

**v18 result** (`AEDKxjuE`, inferred): **LB 0.55472, new best** (F1 0.5678, APLS 0.5562, TOPO 0.5198), rank 117/538, 20/80. Hysteresis transferred at about half the local gain (+0.0022 vs +0.0046). Ticked: `AEDKxjuE` and `2qEz66kA`.

## cnx_384 run (prepared 11-30)

U-Net + `tu-convnext_small.fb_in22k_ft_in1k` (Apache 2.0), `--input-scale 1.5`, 30 epochs, batch 12, AdamW decoder lr 5e-4, encoder 0.1x, weight decay 0.01, BCE+Dice, base aug. New `train.py` options `--encoder-lr-mult --weight-decay --encoder-weights`; `load_model` no longer fetches ImageNet weights. Drive: `hotosm_cnx_384_colab.ipynb` + `hotosm_code_cnx.zip`. Output `hotosm_ckpts/best_Unet_tu-convnext_small.fb_in22k_ft_in1k_cnx_384.pth`.
Local checks used random init (pretrained download not tested locally): net outputs 384x384; train/resume/reload OK; peak 2.2 GB at batch 4; 2-tile CPU overfit Dice 0.01 to 0.92 in 40 steps. Not started on Colab.
- SegFormer MiT weights dropped: NVIDIA licence is non-commercial. (Earlier v7 used MiT; not in current blends.)
- Planned transformer member: Swin-Small/Base 384 with UPerNet or FPN (user's note: MIT); check smp support and weight licence first.
- Possible test, no retraining: vectorise at 384 px and divide coordinates by 1.5, instead of downsampling logits to 256.

## cnx_384 results (Colab done 11-30)

Best epoch 9 of 30 (quick F1 0.5314), then overfit (train Dice 0.61, val Dice 0.476 at best to 0.454 at end). Checkpoint in `configs/checkpoints/` (MD5 matches Drive); Colab showed 0 active sessions. Local val, all / no-ee (`logs/score_cnx.jsonl`), C = ConvNeXt:

| mix | th 0.32 | hyst 0.44/0.25 |
|---|---|---|
| C | 0.5668 / 0.5218 | 0.5680 / 0.5227 |
| UDFAB+HH (v17/v18) | 0.5770 / 0.5308 | 0.5816 / 0.5341 |
| UDFAB+HH+C | 0.5766 / 0.5304 | 0.5798 / 0.5324 |
| UDFAB+HH+CC | 0.5776 / 0.5317 | 0.5808 / 0.5336 |
| B+HH+CC | 0.5774 / 0.5326 | 0.5825 / 0.5355 |
| H+C | 0.5761 / 0.5313 | 0.5792 / 0.5338 |
| B+H+C | 0.5802 / 0.5343 | 0.5831 / 0.5362 |

**v19** `submissions/sub_v19_bhc_hyst44_25.csv` = B+H+C equal with hysteresis 0.44/0.25: built, verified, in Downloads, not uploaded (11-30 11:17 UTC). +0.0015 over v18 locally, best of several mixes, so within noise.

**v19 result** (`DX6yAcF5`, user screenshot 11-30): **LB 0.55512, new best** (F1 0.5688, APLS 0.5544, TOPO 0.5220), rank 122/538, 21/80 (daily 3/3 on 11-30). +0.0004 over v18, so within noise: the 3-model B+H+C blend matches the 6-model v18. Ticked: `DX6yAcF5` (v19) and `AEDKxjuE` (v18).
Leaderboard 11-30: #1 Summit **0.98381** (13 subs), almost certainly test labels from the public source dataset (see data check above); #2 Modar18224 0.64722, #3 Paul_K 0.64375. The realistic target is about 0.64; our gap is about 0.09.

## 12-01: vectorising at 384 px (no gain) and line smoothing (small gain)

New: `cache_val_probs.py --out-size 384` (models with `input_scale` return native logits via `model.return_native`; 256 px models are upsampled), `mask_to_wkt_scaled` in `src/postprocessing.py` (vectorise at the stored size with pixel settings scaled, then divide coordinates). `tune_postproc_full.py` now takes `hyst_high`/`hyst_low` and reports `no_ee`. Log `logs/tune_384vec.jsonl`. B+H+C, hysteresis 0.44/0.25, all / no-ee:

| simplify (in 256 px units) | 0.4 | 0.6 | 0.9 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|
| 256 px | - | 0.5831 / 0.5359 | **0.5863 / 0.5405** | 0.5858 | 0.5856 | 0.5846 |
| 384 px | 0.5833 / 0.5361 | 0.5867 / 0.5408 | 0.5857 | 0.5868 | 0.5855 | 0.5838 |

- **Resolution adds nothing:** the first 384 px result (+0.0036) was only because the scaled tolerance meant more smoothing. At equal smoothing 256 and 384 tie. Do not build 384 px test maps.
- **Smoothing:** simplify 0.9 gains +0.003 locally (APLS +0.017, F1 -0.004; TOPO flat). Max gap 7-14 px makes no difference. Simplify 0.6 came from the starter notebook and was never tuned on the full score. Risk: the gain is mostly in local APLS, which is more lenient than Zindi's.
- **v20** `submissions/sub_v20_bhc_hyst_simp09.csv` = v19 with simplify 0.9 (`qAXXjUCo`): **LB 0.55371, below v19** (F1 0.5656 vs 0.5688, APLS 0.5551 vs 0.5544, TOPO 0.5219 vs 0.5220). 22/80.
- **Lesson:** local APLS rewards smoothing (path length) far more than Zindi's APLS does; Zindi's barely moved while F1 fell as predicted. Keep simplify 0.6. Do not tune line-geometry settings with local APLS; trust local F1 and model-level comparisons.

## 12-01: b4_384_e50 run (moved to Colab)

Same as b4_384 (U-Net++ EfficientNet-B4, `--input-scale 1.5`, base aug, select by F1, lr 5e-4, batch 12) but **50 epochs**.
- A local run (batch 8; batch 12 overflows the 6 GB GPU) did 3 epochs at about 5.3 min each (quick F1 0.4416, 0.4772, 0.4906, close to b4_384's 0.4588, 0.4856, 0.4943) and was stopped at the user's request. Partial checkpoints deleted; log kept as `logs/train_b4_384_e50_local_aborted.log`.
- **Colab:** `colab/hotosm_b4_384_e50_colab.ipynb` + `colab/hotosm_code_e50.zip` (current `train.py` and `src/`), copied to Windows Downloads 12-01 15:44 +08. The user uploads both to `My Drive/Colab Notebooks/Hotosm/` (the data bundle is already there) and runs it on a T4. The 30-epoch run took at most about 4 h (about 8 min per epoch), so expect about 7 h. It resumes on Run all; the last cell disconnects the runtime.
- Output: `hotosm_ckpts/best_UnetPlusPlus_efficientnet-b4_b4_384_e50.pth`. Copy to `configs/checkpoints/` and check the MD5 against Drive.
- When done: cache val maps (`cache_val_probs.py --name h50 --checkpoints configs/checkpoints/best_UnetPlusPlus_efficientnet-b4_b4_384_e50.pth`), score alone and in B+H50+C and B+H+H50+C with hysteresis 0.44/0.25 and simplify 0.6; judge mainly on local F1 and no-ee. Compare with b4_384 (best epoch 28, quick F1 0.5362).

## 12-08: leaderboard, missing Train.csv, offset check

- Leaderboard (user screenshot): rank 178, 22 subs, best 0.55512. #1 3B 0.65782 (F1 .6436, APLS .6568, TOPO .6949), #2 BlackOrange 0.64953. Gap to #1 0.103.
- `data/raw/Train.csv` was missing (folder mtime 12-08 12:53 +08). The user later said they removed it ON PURPOSE: User decision 12-08: KEEP the restored copy until the last submission is done; do not delete before then. Claude had already restored it from `HOTOSM_Train(2).zip` (MD5 6728f316664f32324461a48244099168, same as the copy in the Colab bundle); the val split matches the cached ids.
- No systematic offset in predictions: shifting B+H+C lines by -2..+2 px lowers val F1 in every direction (0.5233 at 0,0).
- Running: 8-fold + reflect-pad TTA on val (`scripts/cache_tta8.py`, `logs/tta8_val.log`).

## 12-08: tiles form mosaics; labels look offset; A* bridging no help

- `scripts/check_tile_borders.py` (log `logs/check_tile_borders.log`) + mutual-match check: 10,601 right and 10,624 down links; 9,123/9,123 2x2 loops close; 61 groups (largest 2,881); only 2 groups mix train and test. Neighbour table `data/processed/tile_neighbours.npz`. A 4x4 block checked by eye is seamless.
- So the random val split is spatially leaked (val tiles border train tiles); a block split by mosaic is possible.
- NOT used on test. Using neighbouring test tiles as context/stitching needs the organisers' view first (code-review risk).
- 12 weak val tiles viewed: several have GT lines a few metres beside the visible road (predictions on the road), plus unmapped/invisible paths. Global shift test peaks at 0, so offsets are local.
- `scripts/test_astar_bridging.py` (probability path bridging, B+H+C): no gain at 6 m (0.5830 vs 0.5831), worse at 12-20 m (down to 0.578). Not adopted.

## 12-08: test-time augmentation and neighbour context (val, B+H+C, hyst)

| variant | all / no-ee | F1 | empty |
|---|---|---|---|
| 4 flips (v19) | 0.5831 / 0.5362 | 0.5233 | 30.1% |
| 8-fold D4 | 0.5833 / 0.5357 | 0.5219 | 30.9% |
| D4 + 32 px reflect pad | 0.5477 / 0.4925 | 0.4932 | 35.9% |
| D4 + 32 px real neighbour pixels | 0.5892 / 0.5445 | 0.5312 | 27.0% |

Real context vs D4: 95% CI [-0.0002, +0.012] (all), [+0.003, +0.015] (no-ee). Val neighbours are often training tiles (possibly optimistic). Scripts `cache_tta8.py`, `cache_context_val.py` (first context run was invalid: resize bug, fixed). NOT applied to test: waiting on the organisers' answer about using neighbouring test tiles.

## Next steps (updated 11-30)

1. **Best remains v19** (0.55512). v20 (simplify 0.9) scored 0.55371, so post-processing is exhausted. Remaining gains must come from the models.
2. **Final selections ticked:** v19 `DX6yAcF5` (0.55512) and v18 `AEDKxjuE` (0.55472). Revisit before 12-13.
3. **Candidate directions** (post-processing is close to its ceiling; gains come from the models):
   - more epochs or regularisation for 384 px B4 (best epoch 28 of 30, still improving)
   - a transformer member: Swin-Small/Base with UPerNet or FPN (check smp support and the weight licence)
   - (tested 12-01: vectorising at 384 px adds nothing beyond smoothing)
   - regularise ConvNeXt (it overfit after epoch 9)
4. **Before every upload:** run the checklist in `DAILY_SUBMISSION_LOG.md` (`scripts/verify_submission.py`). **Ask the user before any Zindi submission.**
5. **Housekeeping:** `data/processed/` holds about 10 GB of cached probability files; `best_UnetPlusPlus_efficientnet-b4.pth` (11-19) is a failed run.

## Competition chat, read 2026-12-08

- No staff answer found (threads checked) on neighbouring test tiles as context (36485, 36774, 36818), pseudo-labelling, or external OSM (36253). Two participants have disclosed using neighbour tiles (36485 reply, 37112). Not applied to our test predictions.
- Staff post 36866 (2 Dec): test labels prohibited, including reconstructed ones; code may be requested during the competition, due in 24 h. We used none.
- Rules require disclosing external data; the Data tab also asks to disclose pretrained models. We have not posted a disclosure yet.
- Zindi shows Close 14 Dec 26, "6 days left" (our records say 12-13). Plan to finish by 12-13.
- A participant (37125) reports ~24% of correctly found road length is scored wrong because label lines are shifted ~3 m; re-aligning labels, external data and sharper imagery each gave < 0.005 in their tests (not verified by us).
- **Decision (user, 2026-12-08):** leave neighbour-tile context out unless Zindi staff approve it. Finals stay v19 `DX6yAcF5` + v18 `AEDKxjuE`.

## 2026-12-08: v19 forensics and multi-task Swin-B pipeline

No more v19 micro-tweaks. No AutoML/Optuna: explicit grids only.

**Forensics** (`scripts/forensic_v19.py`, `logs/forensic_v19.log`, `logs/offsets_by_component.csv`):
- Folds by whole mosaic: `data/processed/folds_mosaic5.csv` (61 components, 55 with 2+ tiles; labelled per fold 2401/1210/1215/1210/1210).
- **No leak-free score exists for v19**: every component holding a val tile also holds v19 training tiles; only 4 of 1087 val tiles touch no training tile. A true OOF needs retraining.
- v19 val (leaked): all 0.5831 (APLS .6238, TOPO .6713); no-ee 0.5359 (.5245, .5846). CF1/P/R at 1 m .5233/.5512/.4981; 2 m .7096; 3 m .7843; 5 m .8336.
- Empty tiles: GT empty 227 right / 31 wrong; GT roads 100 predicted empty / 729.
- Noding: submitted v19 has 6215 line contacts, all on shared exact vertices; 18 dangling ends within 1.5 px of another line.
- Offsets: global best shift (0,0). Per component (21 with 5+ val road tiles) only 2 exceed 1.5 m. Per tile 63% of 651 measurable tiles exceed 1.5 m (39.9% with a clear probability gain); noisy, 24% hit the 16 px search limit.
- GT-using upper bounds (not usable on test): per-component shift +0.007 (CF1 .5331), per-tile shift +0.096 (CF1 .6833, APLS .6410, TOPO .7270).

**New pipeline:** `src/multitask.py`, `src/mosaic.py`, `scripts/train_multitask.py`, `colab/hotosm_swinb_multitask_colab.ipynb` + `colab/hotosm_code_swinb.zip` (both copied to Windows Downloads, not to Drive; **not trained**).
- Common 0.30 m/px, 512 crops composed from train tiles only, heads centreline (sigma 1.3 m) / 4 m mask / junction / orientation; SatlasPretrain Aerial_SwinB_SI (ODC-BY: disclose if used; licence page header says apache-2.0, README and card text say ODC-BY).
- Test inference is one tile at a time; test-mosaic stitching is not implemented.
- Local checks: oracle targets through the inference mapping score 0.975; training and inference framing identical; learns when overfitting 8 crops. Real Satlas weights not downloaded or tested (loader tested with a same-layout dummy).
- Not done: ConvNeXt-Large, SAM-Road, SpaceNet 3 pretraining.
- Fold-1 scores of the new model are NOT comparable with v19's leaked numbers.
