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
        classes: int = 1,
        input_scale: float = 1.0
    ):
        super().__init__()
        self.input_scale = input_scale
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
        if self.input_scale == 1.0:
            return self.model(x)
        # Run the network on an enlarged tile, return logits at the original tile size
        size = x.shape[-2:]
        x = nn.functional.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        logits = self.model(x)
        if getattr(self, "return_native", False):
            return logits.float()  # keep the enlarged resolution (for high-res vectorisation)
        return nn.functional.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)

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


def _soft_erode(x: torch.Tensor) -> torch.Tensor:
    p1 = -nn.functional.max_pool2d(-x, (3, 1), (1, 1), (1, 0))
    p2 = -nn.functional.max_pool2d(-x, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(x: torch.Tensor) -> torch.Tensor:
    return nn.functional.max_pool2d(x, (3, 3), (1, 1), (1, 1))


def soft_skeleton(x: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Differentiable morphological skeleton (Shit et al., clDice, CVPR 2021)."""
    skel = nn.functional.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = nn.functional.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + nn.functional.relu(delta - skel * delta)
    return skel


class BCEDiceClDiceLoss(nn.Module):
    """BCE + soft Dice + soft clDice. clDice rewards topologically connected centrelines."""

    def __init__(self, bce_weight=0.5, dice_weight=0.5, cldice_weight=0.5, iters=5, smooth=1.0):
        super().__init__()
        self.base = BCEDiceLoss(bce_weight, dice_weight)
        self.cldice_weight, self.iters, self.smooth = cldice_weight, iters, smooth

    def forward(self, logits, targets):
        loss = self.base(logits, targets)
        if self.cldice_weight <= 0:
            return loss
        with torch.autocast(device_type=logits.device.type, enabled=False):
            p = torch.sigmoid(logits.float())
            t = targets.float()
            sp, st = soft_skeleton(p, self.iters), soft_skeleton(t, self.iters)
            tprec = ((sp * t).sum() + self.smooth) / (sp.sum() + self.smooth)
            tsens = ((st * p).sum() + self.smooth) / (st.sum() + self.smooth)
            cl = 1.0 - 2.0 * tprec * tsens / (tprec + tsens)
        return loss + self.cldice_weight * cl
