#!/usr/bin/env bash
# Wait until the shared GPU has been idle for 10 minutes, then train U-Net++ R34 for 80 epochs
# with strong augmentation. Crashes are retried with --resume (after waiting for the GPU again).
cd "$(dirname "$0")/.." || exit 1
log=logs/train_aug80.log

wait_for_gpu() {
    local idle=0 used
    while [ "$idle" -lt 20 ]; do    # 20 checks x 30 s, all under 1000 MiB used
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ -n "$used" ] && [ "$used" -lt 1000 ]; then idle=$((idle + 1)); else idle=0; fi
        sleep 30
    done
}

for attempt in 1 2 3 4 5 6; do
    echo "QUEUE waiting for GPU, attempt $attempt $(date -u +%FT%TZ)" >> "$log"
    wait_for_gpu
    echo "QUEUE start attempt $attempt $(date -u +%FT%TZ)" >> "$log"
    if .venv/bin/python -u scripts/train.py --arch UnetPlusPlus --encoder resnet34 --epochs 80 \
        --batch-size 16 --run-name aug80 --select-by f1 --aug strong --resume >> "$log" 2>&1; then
        echo "QUEUE done $(date -u +%FT%TZ)" >> "$log"
        exit 0
    fi
    echo "QUEUE crash attempt $attempt $(date -u +%FT%TZ)" >> "$log"
done
echo "QUEUE gave up" >> "$log"
exit 1
