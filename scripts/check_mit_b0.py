import os, glob

log_path = "/mnt/c/Users/ASUS/.gemini/antigravity/brain/fffb73bb-a0cf-487c-8246-85e9b910b20f/.system_generated/tasks/task-1164.log"
if os.path.exists(log_path):
    with open(log_path, 'r', errors='ignore') as f:
        text = f.read()
    lines = text.replace('\r', '\n').split('\n')
    for l in lines:
        l_s = l.strip()
        if any(k in l_s for k in ['Epoch ', 'New best', 'Training Complete']):
            print(l_s)
else:
    print("Log not found")

ckpt = "configs/checkpoints/best_Unet_mit_b0.pth"
if os.path.exists(ckpt):
    sz = os.path.getsize(ckpt) / (1024*1024)
    print(f"\n[Checkpoint Found] {ckpt} ({sz:.2f} MB)")
