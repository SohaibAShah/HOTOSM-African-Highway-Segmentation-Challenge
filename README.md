# HOTOSM African Highway Segmentation Challenge

[![Platform](https://img.shields.io/badge/Platform-Zindi-2B59C3.svg)](https://zindi.world/competitions/hotosm-african-highway-segmentation)
[![Host](https://img.shields.io/badge/Host-Humanitarian%20OpenStreetMap%20Team-D73F3F.svg)](https://www.hotosm.org/)
[![Best Public LB](https://img.shields.io/badge/Best%20Public%20LB-0.55512-10B981.svg)](#results--progression)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.4.0-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](#license--attribution)

End-to-end deep learning and topological vectorization pipeline for the **[HOTOSM African Highway Segmentation Challenge](https://zindi.world/competitions/hotosm-african-highway-segmentation)** on Zindi — extracting 2D WKT `MULTILINESTRING` road centrelines from 256×256 aerial/satellite imagery tiles across African cities (Freetown, Nairobi, and Stellenbosch) to support HOT's open-source `fAIr` mapping tool.

### Competition Links
- **Competition Page:** https://zindi.world/competitions/hotosm-african-highway-segmentation
- **Leaderboard:** https://zindi.world/competitions/hotosm-african-highway-segmentation/leaderboard
- **Dataset & Overview:** https://zindi.world/competitions/hotosm-african-highway-segmentation/data
- **Host Organization:** [Humanitarian OpenStreetMap Team (HOT)](https://www.hotosm.org/) · [`fAIr` AI-assisted mapping](https://github.com/hotosm/fAIr)

---

## Highlights & Final Standing

- **Best Public Leaderboard Score:** **`0.55512`** (`sub_v19_bhc_hyst44_25.csv`, **+0.30373** over the official benchmark `0.25139` and **+0.07121** over our initial baseline `0.48391`)
- **Leaderboard Rank:** **178 / 538** participants (`22 / 80` submissions used)
- **Best Sub-Metric Breakdown (`v19`):**
  - **Buffered Centreline F1 (1 m):** `0.5688`
  - **APLS:** `0.5544`
  - **TOPO F1:** `0.5220`

---

## Challenge & Evaluation Metric

Models predict road centrelines in tile pixel coordinates (`[0, 255] × [0, 255]`) formatted as 2D Well-Known Text (`MULTILINESTRING` or `MULTILINESTRING EMPTY`), with `metres_per_pixel` left blank in the submission CSV.

Submissions are evaluated by a weighted multi-metric score combining pixel-level centreline accuracy and graph connectivity:

$$\text{Score} = 0.50 \times \text{Buffered Centreline F1}_{(1\text{m})} + 0.30 \times \text{APLS} + 0.20 \times \text{TOPO F1}$$

---

## Solution Architecture

### 1. Multi-Backbone & Multi-Resolution Ensemble (`v19`)
Our top-scoring pipeline blends three diverse encoder-decoder models trained for 30–40 epochs with **BCE + Soft Dice loss**, cosine annealing, and **4-fold geometric Test-Time Augmentation (TTA)** (identity, horizontal flip, vertical flip, 180° rotation):

| Model Component | Architecture | Backbone | Input Resolution | Epochs | Role in Blend |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **B** (`b4_40`) | U-Net++ | `efficientnet-b4` | 256 × 256 | 40 | Multi-scale dense skip features |
| **H** (`b4_384`) | U-Net++ | `efficientnet-b4` | 384 × 384 (`scale=1.5`) | 30 | High-resolution thin-road recovery |
| **C** (`cnx_384`) | U-Net | `convnext_small` | 384 × 384 (`scale=1.5`) | 30 | Modern ConvNet receptive field diversity |

### 2. Topology-Preserving Vectorization (`src/postprocessing.py`)
1. **Hysteresis Thresholding (`0.44` high / `0.25` low):** Retains high-confidence road cores while tracing connected lower-confidence feeder roads and occluded segments.
2. **Zhang–Suen Thinning:** Reduces binary road masks to 1-pixel topological skeletons.
3. **Endpoint Gap Bridging (`max_gap_px=10`):** Connects severed road fragments across shadows and tree canopies via `cKDTree` spatial lookup.
4. **Noise Filtering & Simplification:** Removes micro-components (`< 10 px`), traces junction-aware graph paths, applies Ramer–Douglas–Peucker simplification (`tolerance=0.60`), and exports WKT `MULTILINESTRING` bounded to `4,096` vertices per tile.

### 3. Local Full-Metric Evaluation & Forensics (`src/topo_metrics.py`)
- Built a faithful local proxy of the full competition metric (**Buffered F1 + SpaceNet-style APLS + Biagioni/Eriksson TOPO F1**) to rank models and post-processing variants offline using cached probability maps (`data/processed/val_probs_*.npz`).
- Implemented mosaic adjacency discovery (`src/mosaic.py`, `scripts/check_tile_borders.py`) and 5-fold mosaic-grouped splits (`folds_mosaic5.csv`) to audit spatial leakage and label-offset upper bounds (`scripts/forensic_v19.py`).
- Prototyped a 5-head multi-task SwinV2-B (`Aerial_SwinB_SI`) pipeline (`src/multitask.py`, `scripts/train_multitask.py`) predicting Gaussian centrelines, road masks, junctions, and road orientation `(cos 2θ, sin 2θ)`.

---

## Results & Progression

| Version | Submission | Public LB | Centreline F1 | APLS | TOPO F1 | Key Change |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| — | Official Benchmark | `0.25139` | `0.3261` | `0.1780` | `0.1747` | Reference baseline |
| `v1` | `sub_v1_unet_resnet34.csv` | `0.48391` | — | — | — | 6-ep U-Net (ResNet34), BCE+Dice |
| `v2` | `sub_v2_tta_bridge.csv` | `0.49339` | — | — | — | 4-fold TTA + 6 px gap bridging (`th=0.40`) |
| `v3` | `sub_v3_ensemble_unet_unetpp.csv` | `0.50926` | — | — | — | U-Net + 10-ep U-Net++ (ResNet34) |
| `v4` | `sub_v4_tri_ensemble.csv` | `0.51160` | — | — | — | + DeepLabV3+ (ResNet34) |
| `v5` | `sub_v5_tri_ensemble_opt.csv` | `0.51649` | `0.5444` | `0.5105` | `0.4557` | `th=0.32`, `max_gap_px=10` |
| `v9` | `sub_v9_unetpp_plain40.csv` | `0.53891` | `0.5543` | `0.5314` | `0.5117` | Single U-Net++ (ResNet34) trained 40 epochs |
| `v14` | `sub_v14_udf_aug80_th032.csv` | `0.54213` | `0.5590` | `0.5343` | `0.5117` | 40-ep U+D+F + 80-ep strong-aug U-Net++ |
| `v15` | `sub_v15_udfab4_th032.csv` | `0.54628` | `0.5629` | `0.5415` | `0.5119` | + EfficientNet-B4 U-Net++ (40 ep) |
| `v17` | `sub_v17_udfabhh_th032.csv` | `0.55252` | `0.5692` | `0.5488` | `0.5164` | + EfficientNet-B4 U-Net++ @ 384 px |
| `v18` | `sub_v18_udfabhh_hyst44_25.csv` | `0.55472` | `0.5678` | **`0.5562`** | `0.5198` | Hysteresis thresholding (`0.44 / 0.25`) |
| **`v19`** | **`sub_v19_bhc_hyst44_25.csv`** | **`0.55512`** | **`0.5688`** | `0.5544` | **`0.5220`** | **Equal-weight B4-256 + B4-384 + ConvNeXt-384 + Hysteresis** |
| `v20` | `sub_v20_bhc_hyst_simp09.csv` | `0.55371` | `0.5656` | `0.5551` | `0.5219` | `simplify=0.9` (reverted; `0.6` kept) |

### Key Takeaways from Experiments
- **Training Schedule > Early Ensembling:** Extending U-Net++ from 10 to 40 epochs (`v9`, `0.53891`) outperformed our 10-epoch multi-model ensemble (`v5`, `0.51649`) by **+0.0224**.
- **Higher Input Resolution (`384×384`):** Upscaling inputs inside the model (`--input-scale 1.5`) yielded a **+0.0062** jump (`v17`) by preserving narrow rural roads and junctions.
- **Hysteresis Thresholding (`0.44 / 0.25`):** Outperformed single global thresholds on both APLS (`0.5562`) and TOPO F1 (`0.5220`).
- **What Did Not Transfer:** Soft clDice (`cldice40`), T-junction dead-end snapping (`v8`), A* probability path bridging (`test_astar_bridging.py`), and over-aggressive line simplification (`v20`, `0.9 px`) all degraded or failed to improve leaderboard performance.

---

## Repository Structure

```text
HOTOSM-African-Highway-Segmentation-Challenge/
├── README.md                        # Project overview, results, and usage guide
├── DAILY_SUBMISSION_LOG.md          # Complete experiment & submission ledger (v1–v20)
├── HANDOFF.md                       # Detailed engineering notes & ablations
├── CLAUDE.md                        # Competition rules & verification protocol
├── competition_status.json          # Final leaderboard & quota snapshot
├── requirements.txt                 # Python dependencies
├── src/
│   ├── dataset.py                   # PyTorch Dataset, pre-rasterized masks & augmentations
│   ├── models.py                    # SMP wrappers, input scaling, BCE+Dice & clDice losses
│   ├── metrics.py                   # Micro 1 m buffered centreline F1
│   ├── topo_metrics.py              # Local APLS, TOPO F1, and composite scorer
│   ├── postprocessing.py            # Zhang-Suen thinning, hysteresis, gap bridging, WKT export
│   ├── utils.py                     # WKT parsing, rasterization, and geometry helpers
│   ├── mosaic.py                    # Tile adjacency & connected mosaic component builder
│   └── multitask.py                 # Multi-task SwinV2-B road/junction/orientation pipeline
├── scripts/
│   ├── extract_data.py              # Unpack raw Zindi competition archives
│   ├── prepare_masks.py             # Pre-rasterize 256×256 ground-truth masks
│   ├── train.py                     # AMP training loop with buffered F1 & checkpointing
│   ├── train_multitask.py           # Multi-task SwinV2-B training script
│   ├── cache_val_probs.py           # Cache TTA validation/test probability maps (.npz)
│   ├── tune_postproc_full.py        # Offline grid search on local F1 + APLS + TOPO
│   ├── probs_to_submission.py       # Blend cached .npz probability maps -> verified CSV
│   ├── generate_ensemble_submission.py # End-to-end multi-model TTA inference
│   ├── verify_submission.py         # Strict 5-point Zindi WKT & schema validator
│   └── forensic_v19.py              # Spatial leakage, noding & shift-offset forensics
├── colab/                           # Google Colab T4 notebooks for 384 px & Swin-B runs
└── notebooks/
    └── HOTOSM_Starter_Notebook.ipynb
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Preparation
Place `HOTOSM_Train(2).zip` and `HOTOSM_Test(2).zip` in `data/raw/` (downloaded from Zindi), then extract and pre-rasterize masks:
```bash
python scripts/extract_data.py
python scripts/prepare_masks.py
```

### 3. Train a Segmentation Model
```bash
python scripts/train.py \
  --arch UnetPlusPlus \
  --encoder efficientnet-b4 \
  --input-scale 1.5 \
  --batch-size 12 \
  --epochs 30 \
  --lr 5e-4 \
  --select-by f1 \
  --run-name b4_384
```

### 4. Cache Probability Maps & Tune Post-Processing
```bash
python scripts/cache_val_probs.py \
  --name b4_384 \
  --checkpoints configs/checkpoints/best_UnetPlusPlus_efficientnet-b4_b4_384.pth

python scripts/tune_postproc_full.py \
  --probs data/processed/val_probs_b4_384.npz \
  --grid hyst_high=0.40,0.44 hyst_low=0.25,0.30
```

### 5. Generate & Verify Submission
```bash
python scripts/probs_to_submission.py \
  --probs data/processed/test_probs_bhc.npz \
  --out submissions/sub_v19_bhc_hyst44_25.csv \
  --hysteresis 0.44 0.25

python scripts/verify_submission.py \
  submissions/sub_v19_bhc_hyst44_25.csv \
  data/raw/Test.csv
```

---

## License & Attribution

- **Competition Data:** Provided by the Humanitarian OpenStreetMap Team (HOT) and Zindi under competition terms (not redistributed in this repository).
- **Pretrained Backbones:** ImageNet-pretrained `resnet34`, `efficientnet-b4`, and `convnext_small` (`timm` / `segmentation-models-pytorch`, Apache 2.0 / BSD-3).
- **Code:** Released for research and educational reproducibility.
