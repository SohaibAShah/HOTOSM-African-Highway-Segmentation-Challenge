import torch
ckpt = torch.load("configs/checkpoints/best_UnetPlusPlus_efficientnet-b4.pth", map_location="cpu")
print("Arch:", ckpt.get("arch"))
print("Encoder:", ckpt.get("encoder"))
print("Epoch:", ckpt.get("epoch"))
print("Best Score:", ckpt.get("best_score"))
print("Val Dice:", ckpt.get("val_dice"))
print("Val IoU:", ckpt.get("val_iou"))
