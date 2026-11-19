# HOTOSM African Highway Segmentation Challenge

Repository for the **HOTOSM African Highway Segmentation Challenge** hosted on Zindi by the **Humanitarian OpenStreetMap Team (HOT)**.

## 1. Challenge Summary
- **URL**: [https://zindi.world/competitions/hotosm-african-highway-segmentation](https://zindi.world/competitions/hotosm-african-highway-segmentation)
- **Task**: Automatic road network and highway extraction from high-resolution aerial and satellite tiles across Africa.
- **Evaluation**: Weighted multi-metric score:
  - **50% Buffered Centreline F1** (micro, 1m tolerance buffer)
  - **30% APLS** (Average Path Length Similarity)
  - **20% TOPO F1** (Graph topological connectivity)

## 2. Directory Structure
```
Zindigi_HOTSOM/
├── CLAUDE.md                   # Core constraints, rules, and verification checklist
├── DAILY_SUBMISSION_LOG.md     # Daily submission tracking ledger
├── README.md                   # Project overview & architectural guide
├── requirements.txt            # Python dependencies
├── configs/                    # Training and inference configuration files
├── data/
│   ├── raw/                    # Raw competition archives (HOTOSM_Train.zip, HOTOSM_Test.zip)
│   └── processed/              # Extracted images, rasterized masks, cached graphs
├── notebooks/                  # EDA, starter notebook, error analysis
├── scripts/
│   ├── verify_submission.py    # Strict submission validator
│   ├── train.py                # Segmentation training loop
│   ├── evaluate.py             # Validation metric evaluator (F1, APLS surrogate)
│   └── generate_submission.py  # End-to-end vector extraction & submission export
├── src/
│   ├── dataset.py              # PyTorch Dataset with scale-aware augmentations
│   ├── models.py               # Segmentation backbones (UNet, SegFormer, D-LinkNet)
│   ├── postprocessing.py       # Skeletonization, graph extraction, WKT vectorization
│   └── utils.py                # Geometry rasterization, parsing, WKT tools
└── submissions/                # Generated submission CSVs
```

## 3. Methodological Roadmap
1. **Scale-Aware Preprocessing**:
   - Training images come from Freetown, Nairobi, and Stellenbosch with varying `metres_per_pixel` ground sampling distances.
   - Ground resolution normalization or scale-conditioned training to prepare models for unseen test geographies.
2. **Segmentation Architectures**:
   - High-resolution road networks benefit from architectures with large receptive fields and dilation: **D-LinkNet**, **SegFormer (B2/B3)**, **ConvNeXt-UNet**, and **HRNet**.
   - Loss function: Composite loss combining Binary Cross-Entropy (BCE), Dice Loss, and soft-skeleton / clDice loss (topology-preserving loss).
3. **Topology-Preserving Post-Processing**:
   - Mask thresholding $\to$ morphological skeletonization (`skimage.morphology.skeletonize`).
   - LineString vectorization & Ramer-Douglas-Peucker (RDP) simplification.
   - Small gap bridging (`networkx` / graph pruning) to maximize APLS and TOPO F1 connectivity scores.
   - Conversion to compliant 2D WKT `MULTILINESTRING`.
