import segmentation_models_pytorch as smp

print("Testing pretrained mit_b0:")
try:
    m = smp.Unet('mit_b0', encoder_weights='imagenet', in_channels=3, classes=1)
    print("  [OK] mit_b0 Unet initialized with ImageNet weights")
except Exception as e:
    print(f"  [FAIL] mit_b0: {e}")

print("Testing pretrained FPN resnet34:")
try:
    m = smp.FPN('resnet34', encoder_weights='imagenet', in_channels=3, classes=1)
    print("  [OK] FPN resnet34 initialized with ImageNet weights")
except Exception as e:
    print(f"  [FAIL] FPN: {e}")
