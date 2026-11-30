#!/usr/bin/env bash
# Wait for 5 minutes of idle GPU, predict the test tiles with the aug40 model, then build,
# verify and copy submissions/sub_v13_unetpp_aug40.csv (threshold 0.32). Does not upload.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
log=logs/build_v13.log
out=submissions/sub_v13_unetpp_aug40.csv

ok=0
for attempt in 1 2 3 4 5; do
    echo "QUEUE waiting for GPU, attempt $attempt $(date -u +%FT%TZ)" >> "$log"
    idle=0
    while [ "$idle" -lt 10 ]; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ -n "$used" ] && [ "$used" -lt 1000 ]; then idle=$((idle + 1)); else idle=0; fi
        sleep 30
    done
    echo "QUEUE start $(date -u +%FT%TZ)" >> "$log"
    if .venv/bin/python -u scripts/cache_val_probs.py --name test_aug40 --csv data/raw/Test.csv --batch-size 4 \
        --checkpoints configs/checkpoints/best_UnetPlusPlus_resnet34_aug40.pth >> "$log" 2>&1; then ok=1; break; fi
    echo "QUEUE crash $(date -u +%FT%TZ)" >> "$log"
done
[ "$ok" = 1 ] || { echo "QUEUE gave up" | tee -a "$log"; exit 1; }

OMP_NUM_THREADS=1 .venv/bin/python scripts/probs_to_submission.py --probs data/processed/val_probs_test_aug40.npz \
    --out "$out" --base '{"threshold": 0.32}' --jobs 3 2>&1 | tee -a "$log" || exit 1
.venv/bin/python scripts/verify_submission.py "$out" --test-csv data/raw/Test.csv 2>&1 | tee -a "$log" || exit 1
cp "$out" /mnt/c/Users/ASUS/Downloads/ && echo "QUEUE built and copied $(date -u +%FT%TZ)" | tee -a "$log"
