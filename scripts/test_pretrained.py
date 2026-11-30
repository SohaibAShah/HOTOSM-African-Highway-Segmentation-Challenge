import segmentation_models_pytorch as smp

print("Testing pretrained mit_b0:")
try:
    m = smp.Unet('mit_b0', encoder_weights='imagenet', in_channels=3, classes=1)
    print("  [OK] mit_b0 Unet initialized with ImageNet weights")
except Exception as e:
    print(f"  [FAIL] mit_b0: {e}")

print("Testing pretrained mit_b2:")
try:
    m = smp.Unet('mit_b2', encoder_weights='imagenet', in_channels=3, classes=1)
    print("  [OK] mit_b2 Unet initialized with ImageNet weights")
except Exception as e:
    print(f"  [FAIL] mit_b2: {e}")

print("Testing pretrained Linknet resnet50:")
try:
    m = smp.Linknet('resnet50', encoder_weights='imagenet', in_channels=3, classes=1)
    print("  [OK] Linknet resnet50 initialized with ImageNet weights")
except Exception as e:
    print(f"  [FAIL] Linknet: {e}")
