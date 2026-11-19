"""
Model architectures and loss functions for Highway Segmentation.
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class RoadSegmentationModel(nn.Module):
    """
    Segmentation wrapper supporting modern backbones via segmentation_models_pytorch.
    """
    def __init__(
        self,
        arch: str = "Unet",
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 1
    ):
        super().__init__()
        self.arch = arch
        self.encoder_name = encoder_name

        model_fn = getattr(smp, arch, None)
        if model_fn is None:
            raise ValueError(f"Unknown architecture: {arch}. Choose from smp architectures (Unet, UnetPlusPlus, DeepLabV3Plus, Linknet, etc.)")

        self.model = model_fn(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None # We output raw logits for numerical stability in BCEWithLogitsLoss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy and Soft Dice Loss for thin linear structures (roads).
    """
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)

        # Soft Dice
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
