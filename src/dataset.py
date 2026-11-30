"""
Dataset class and augmentation pipelines for HOTOSM Highway Segmentation.
"""

from pathlib import Path
from typing import Optional, Callable, Dict, Any
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.utils import wkt_to_raster_mask

def get_train_transforms(image_size: int = 256) -> A.Compose:
    return A.Compose([
        A.RandomCrop(height=image_size, width=image_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def get_strong_train_transforms(image_size: int = 256) -> A.Compose:
    """Wider scale, blur / resolution loss, noise and colour shifts, aimed at unseen regions."""
    return A.Compose([
        A.RandomCrop(height=image_size, width=image_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.6, 1.5), translate_percent=(-0.0625, 0.0625), rotate=(-45, 45),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.8),
        A.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.08, p=0.7),
        A.RandomGamma(gamma_limit=(70, 140), p=0.3),
        A.ToGray(p=0.05),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=(3, 7), p=1.0),
            A.Downscale(scale_range=(0.5, 0.9), p=1.0),
        ], p=0.3),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def get_valid_transforms(image_size: int = 256) -> A.Compose:
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

class HighwayDataset(Dataset):
    """
    PyTorch Dataset for Highway image tiles.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transforms: Optional[Callable] = None,
        is_test: bool = False,
        mask_thickness: int = 2
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transforms = transforms
        self.is_test = is_test
        self.mask_thickness = mask_thickness

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        tile_id = str(row["ID"])

        # Image path (try .png first, then bare)
        img_path = self.image_dir / f"{tile_id}.png"
        if not img_path.exists():
            img_path = self.image_dir / tile_id

        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = np.array(Image.open(img_path).convert("RGB"))
        mpp = float(row.get("metres_per_pixel", 0.3)) if not pd.isna(row.get("metres_per_pixel")) else 0.3

        if self.is_test:
            if self.transforms:
                augmented = self.transforms(image=image)
                image = augmented["image"]
            return {
                "image": image,
                "ID": tile_id,
                "metres_per_pixel": torch.tensor(mpp, dtype=torch.float32)
            }

        # Train: use fast pre-rasterized mask if available, fallback to on-the-fly WKT
        mask_file = self.image_dir.parent.parent / "processed" / f"masks_thick{self.mask_thickness}" / f"{tile_id}.png"
        if mask_file.exists():
            mask_img = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            mask = (mask_img > 0).astype(np.float32)
        else:
            geom_str = str(row.get("geometry", "MULTILINESTRING EMPTY"))
            mask = wkt_to_raster_mask(geom_str, height=image.shape[0], width=image.shape[1], line_thickness=self.mask_thickness)
            mask = (mask > 0).astype(np.float32)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].unsqueeze(0) # (1, H, W)
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).unsqueeze(0).float()

        return {
            "image": image,
            "mask": mask,
            "ID": tile_id,
            "metres_per_pixel": torch.tensor(mpp, dtype=torch.float32)
        }
