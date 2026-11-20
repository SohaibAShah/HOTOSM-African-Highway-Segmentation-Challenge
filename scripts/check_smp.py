import segmentation_models_pytorch as smp

archs = ["Unet", "UnetPlusPlus", "DeepLabV3Plus", "FPN", "Linknet", "PAN"]
print("Testing architectures:")
for a in archs:
    try:
        cls = getattr(smp, a)
        print(f"  [OK] {a}")
    except Exception as e:
        print(f"  [FAIL] {a}: {e}")

encoders = ["resnet34", "resnet50", "mit_b0", "mit_b2", "timm-efficientnet-b3", "timm-mobilenetv3_large_100"]
print("\nTesting encoders:")
for enc in encoders:
    try:
        m = smp.DeepLabV3Plus(enc, encoder_weights=None, in_channels=3, classes=1)
        params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"  [OK] DeepLabV3Plus + {enc} ({params:.2f}M params)")
    except Exception as e:
        print(f"  [FAIL] {enc}: {e}")
