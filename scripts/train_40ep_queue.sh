#!/usr/bin/env bash
# Train DeepLabV3+ then FPN (ResNet34, 40 epochs, no clDice, select by buffered F1),
# matching the plain40 U-Net++ run. Crashes (e.g. WSL "CUDA error") are retried with --resume.
cd "$(dirname "$0")/.." || exit 1

for arch in DeepLabV3Plus FPN; do
    log="logs/train_plain40_${arch}.log"
    ok=0
    for attempt in 1 2 3 4 5 6; do
        echo "QUEUE start $arch attempt $attempt $(date -u +%FT%TZ)" >> "$log"
        if .venv/bin/python -u scripts/train.py --arch "$arch" --encoder resnet34 --epochs 40 \
            --batch-size 16 --run-name plain40 --select-by f1 --resume >> "$log" 2>&1; then
            ok=1
            break
        fi
        echo "QUEUE crash $arch attempt $attempt $(date -u +%FT%TZ)" >> "$log"
        sleep 120
    done
    if [ "$ok" = 1 ]; then echo "QUEUE done $arch" >> "$log"; else echo "QUEUE gave up $arch" >> "$log"; fi
done
echo "QUEUE finished"
