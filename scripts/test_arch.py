import segmentation_models_pytorch as smp
m1 = smp.Unet('resnet50', encoder_weights='imagenet', in_channels=3, classes=1)
m2 = smp.UnetPlusPlus('resnet34', encoder_weights='imagenet', in_channels=3, classes=1)
print(f"Unet-resnet50: {sum(p.numel() for p in m1.parameters())/1e6:.2f} M params")
print(f"UnetPlusPlus-resnet34: {sum(p.numel() for p in m2.parameters())/1e6:.2f} M params")
