import os, glob

log_files = glob.glob("/mnt/c/Users/ASUS/.gemini/antigravity/brain/*/.system_generated/tasks/task-723.log")
if not log_files:
    print("Log file not found")
    exit(0)

with open(log_files[0], 'r', errors='ignore') as f:
    text = f.read()

lines = text.replace('\r', '\n').split('\n')
for line in lines:
    line_s = line.strip()
    if any(k in line_s for k in ['Epoch [', 'Val Dice', 'Buffered F1', 'Saved new best', 'Training complete']):
        print(line_s)

# Also check if checkpoint exists
ckpt = "configs/checkpoints/best_DeepLabV3Plus_resnet34.pth"
if os.path.exists(ckpt):
    sz = os.path.getsize(ckpt) / (1024 * 1024)
    print(f"\n[Checkpoint Found] {ckpt} ({sz:.2f} MB)")
else:
    print(f"\n[Checkpoint Pending] {ckpt}")
