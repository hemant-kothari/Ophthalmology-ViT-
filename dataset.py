"""
dataset.py
RetinalDataset — PyTorch Dataset and DataLoader
Multi-Disease Retinal Screening System

Reads unified_labels_preprocessed.csv, loads preprocessed PNGs (steps 1–4 already
applied offline), and applies step 5 (ImageNet normalization) on-the-fly.

For the train split only, applies the augmentation stack defined in the project plan:
    1. Horizontal flip
    2. Rotation ±30°
    3. Conservative colour jitter  (brightness/contrast small, saturation very small)
    4. Gaussian blur               (small kernel, low probability)
    5. Centre-biased random resized crop  (always contains central 60–70% of image)

Augmentation is NEVER applied to the val split.

Per-sample return dict:
    image    : float32 tensor [3, 224, 224]  — ImageNet-normalised
    labels   : float32 tensor [6]            — [dr_presence, dr_severity, glaucoma,
                                                amd, hyp_retinopathy, normal]
    masks    : float32 tensor [6]            — 1=use in loss, 0=mask out
    image_id : str                           — for debugging / failure analysis

Label ordering is fixed and must match the model head ordering:
    index 0  dr_presence
    index 1  dr_severity   (float; 0.0 when mask_dr_severity=0 — gradient zeroed by mask)
    index 2  glaucoma
    index 3  amd
    index 4  hyp_retinopathy
    index 5  normal

Usage:
    from dataset import build_dataloaders
    train_loader, val_loader = build_dataloaders(
        csv_path   = "unified_labels_preprocessed.csv",
        data_root  = "/path/to/dataset_root",   # folder that contains 'preprocessed/'
    )

    # Or build individually:
    from dataset import RetinalDataset
    from torch.utils.data import DataLoader
    ds = RetinalDataset(csv_path, data_root="...", split="train")
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
"""

import os
import warnings
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# Import normalization from preprocessing.py (same directory)
# Do NOT redefine constants here — single source of truth.
import sys
sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import apply_imagenet_normalization, IMAGENET_MEAN, IMAGENET_STD


# ─────────────────────────────────────────────────────────────────────────────
# Label and mask column names — in the exact head order used by the model
# ─────────────────────────────────────────────────────────────────────────────
LABEL_COLS = [
    "dr_presence",
    "dr_severity",
    "glaucoma",
    "amd",
    "hyp_retinopathy",
    "normal",
]
MASK_COLS = [
    "mask_dr_presence",
    "mask_dr_severity",
    "mask_glaucoma",
    "mask_amd",
    "mask_hyp_retinopathy",
    "mask_normal",
]


# ─────────────────────────────────────────────────────────────────────────────
# Custom transform: CentreBiasedCrop
# ─────────────────────────────────────────────────────────────────────────────
class CentreBiasedCrop:
    """
    Centre-biased random resized crop for fundus images.

    Randomly crops a square region from the image, then resizes back to
    the original size. The crop is constrained so it always contains the
    central (centre_min_frac × centre_min_frac) region of the image,
    ensuring the optic disc and macula are never fully removed.

    Parameters
    ----------
    size : int
        Output size (square). Same as input size for fundus images (224).
    scale : tuple of float
        Fraction of original image area to crop, e.g. (0.80, 1.00).
        Combined with the centre constraint, effectively prevents crops
        that remove central structures.
    centre_min_frac : float
        Minimum central fraction that must be contained in every crop.
        0.65 means the central 65%×65% (≈145×145 px at 224) is always
        present in the crop. The plan specifies 60–70%; 0.65 centres this.
    """

    def __init__(
        self,
        size: int = 224,
        scale: tuple = (0.80, 1.00),
        centre_min_frac: float = 0.65,
    ):
        self.size = size
        self.scale = scale
        self.centre_min_frac = centre_min_frac

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        img : torch.Tensor [C, H, W] or PIL image
        Returns tensor [C, size, size].
        """
        # Convert to tensor if PIL
        if not isinstance(img, torch.Tensor):
            img = TF.to_tensor(img)

        _, H, W = img.shape

        # ── Compute crop size ──────────────────────────────────────────────
        # Square crop — aspect ratio 1:1
        min_side = min(H, W)
        area_lo  = int(self.scale[0] * min_side)
        area_hi  = min_side  # max crop = full image side
        crop_side = torch.randint(area_lo, area_hi + 1, (1,)).item()

        # ── Compute allowed top-left range under centre constraint ─────────
        # The central (centre_min_frac × H) × (centre_min_frac × W) patch must
        # fit inside the crop. That patch has corners:
        #   cx1 = (W - frac*W) / 2 = W*(1-frac)/2
        #   cy1 = (H - frac*H) / 2 = H*(1-frac)/2
        #   cx2 = W*(1+frac)/2
        #   cy2 = H*(1+frac)/2
        # Crop top-left (x0, y0) must satisfy:
        #   x0 <= cx1        (crop starts at or before the central patch)
        #   y0 <= cy1
        #   x0 + crop_side >= cx2   =>   x0 >= cx2 - crop_side
        #   y0 + crop_side >= cy2   =>   y0 >= cy2 - crop_side

        frac = self.centre_min_frac
        cx1 = W * (1.0 - frac) / 2.0
        cy1 = H * (1.0 - frac) / 2.0
        cx2 = W * (1.0 + frac) / 2.0
        cy2 = H * (1.0 + frac) / 2.0

        x0_max = int(min(cx1, W - crop_side))
        x0_min = int(max(0, cx2 - crop_side))
        y0_max = int(min(cy1, H - crop_side))
        y0_min = int(max(0, cy2 - crop_side))

        # Guard against degenerate ranges (shouldn't happen at 224×224 + scale≥0.8)
        if x0_min > x0_max:
            x0_min, x0_max = 0, max(0, W - crop_side)
        if y0_min > y0_max:
            y0_min, y0_max = 0, max(0, H - crop_side)

        x0 = torch.randint(x0_min, x0_max + 1, (1,)).item() if x0_min < x0_max else x0_min
        y0 = torch.randint(y0_min, y0_max + 1, (1,)).item() if y0_min < y0_max else y0_min

        # ── Crop and resize ───────────────────────────────────────────────
        cropped = TF.crop(img, y0, x0, crop_side, crop_side)
        return TF.resize(cropped, [self.size, self.size],
                         interpolation=TF.InterpolationMode.BILINEAR,
                         antialias=True)


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation pipeline (train only)
# ─────────────────────────────────────────────────────────────────────────────
def _build_train_augmentation() -> T.Compose:
    """
    Augmentation stack applied to train images only, in plan-specified order:
        1. Horizontal flip
        2. Rotation ±30°
        3. Conservative colour jitter
        4. Gaussian blur (small kernel, p=0.3 — not every image)
        5. Centre-biased random resized crop

    All transforms operate on uint8 PIL images or tensors before normalization.

    Notes on conservatism:
    - ColourJitter: brightness/contrast at ±0.15, saturation at ±0.05 only.
      Aggressive saturation shifts alter haemorrhage appearance (plan constraint).
    - GaussianBlur: kernel 3×3 or 5×5 (sigma 0.1–1.0), applied with p=0.3.
    - CentreBiasedCrop: scale 0.80–1.00, centre_min_frac=0.65. Ensures the
      optic disc and macula are always present after cropping.
    - Hue is not adjusted — hue shifts alter diagnostic colour signatures.
    """
    return T.Compose([
        # 1. Horizontal flip (safe: retinal pathology has no meaningful L-R asymmetry)
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),  # add immediately after RandomHorizontalFlip

        # 2. Rotation ±30° (safe: lesions appear at arbitrary orientations)
        T.RandomRotation(
            degrees=30,
            interpolation=T.InterpolationMode.BILINEAR,
            fill=0,           # fill newly-exposed corners with black (border colour)
        ),

        # 3. Conservative colour jitter
        #    brightness/contrast: ±15%   — simulates camera exposure variability
        #    saturation: ±5%              — kept very conservative (haemorrhage colour)
        #    hue: 0                       — never adjust hue on fundus images
        T.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.05,
            hue=0.0,
        ),

        # 4. Gaussian blur — simulate minor focus variation across clinical sites
        #    Kernel 5×5, sigma 0.1–1.5, applied with p=0.3 (not every image)
        T.RandomApply([
            T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))
        ], p=0.3),

        # 5. Centre-biased random resized crop
        #    Scale 80–100%, always retains central 65% (optic disc + macula safe)
        #    Must be last spatial transform so crop operates on full augmented image
        CentreBiasedCrop(size=224, scale=(0.80, 1.00), centre_min_frac=0.65),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class RetinalDataset(Dataset):
    """
    PyTorch Dataset for the multi-disease retinal screening corpus.

    Loads preprocessed 224×224 PNGs from disk, applies ImageNet normalization
    (step 5) on-the-fly, and optionally applies the training augmentation stack.

    Parameters
    ----------
    csv_path : str or Path
        Path to unified_labels_preprocessed.csv.
    data_root : str or Path
        Root directory that contains the 'preprocessed/' folder.
        The preprocessed_path column values are relative to this root.
    split : str
        'train' or 'val'. Filters CSV by the 'split' column.
    augment : bool or None
        True  → apply augmentation (forced on regardless of split)
        False → no augmentation (forced off)
        None  → default: augment train, do not augment val
    """

    def __init__(
        self,
        csv_path: Union[str, Path],
        data_root: Union[str, Path],
        split: str,
        augment: Optional[bool] = None,
    ):
        assert split in ("train", "val"), f"split must be 'train' or 'val', got '{split}'"

        self.data_root = Path(data_root)
        self.split     = split

        # ── Load and filter CSV ───────────────────────────────────────────
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"No rows found for split='{split}' in {csv_path}")

        # ── Normalise path separators (CSV may contain Windows backslashes) ─
        self.df = self.df.copy()
        self.df["preprocessed_path"] = (
            self.df["preprocessed_path"]
            .str.replace("\\", "/", regex=False)
        )

        # ── Determine whether to augment ──────────────────────────────────
        if augment is None:
            self._augment = (split == "train")
        else:
            self._augment = augment

        # ── Build augmentation pipeline (train only) ──────────────────────
        self._aug_pipeline = _build_train_augmentation() if self._augment else None

        # ── Pre-build label and mask arrays for fast __getitem__ ──────────
        # Replace -1 sentinel with 0.0 in labels
        # (mask=0 already zeroes the gradient; -1 would be a confusing float in loss)
        labels_raw = self.df[LABEL_COLS].values.astype(np.float32)
        labels_raw = np.where(labels_raw < 0, 0.0, labels_raw)   # -1 → 0.0
        self._labels = labels_raw  # [N, 6]
        self._masks  = self.df[MASK_COLS].values.astype(np.float32)  # [N, 6]

        # Cache image_ids as list for fast string lookup
        self._image_ids = self.df["image_id"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        # ── Load image ────────────────────────────────────────────────────
        rel_path = self.df.iloc[idx]["preprocessed_path"]
        img_path = self.data_root / rel_path

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(
                f"Could not load image: {img_path}\n"
                f"  data_root={self.data_root}, rel_path={rel_path}"
            )
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # uint8 [H, W, 3]

        # ── Augmentation (train split only) ───────────────────────────────
        if self._aug_pipeline is not None:
            # Convert to PIL for torchvision transforms
            from PIL import Image as PILImage
            pil_img = PILImage.fromarray(img)
            # After augmentation, result is a tensor [C,H,W] float32 in [0,1]
            img_tensor = self._aug_pipeline(pil_img)  # [3, 224, 224] float32 [0,1]
            # Convert back to uint8 HWC numpy for normalization
            img = (img_tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

        # ── Step 5: ImageNet normalization ────────────────────────────────
        img_norm = apply_imagenet_normalization(img)  # float32 [H, W, 3]

        # ── Convert to CHW tensor ─────────────────────────────────────────
        image_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1))  # [3, 224, 224]

        # ── Labels and masks ──────────────────────────────────────────────
        labels = torch.from_numpy(self._labels[idx])   # [6] float32
        masks  = torch.from_numpy(self._masks[idx])    # [6] float32

        return {
            "image":    image_tensor,
            "labels":   labels,
            "masks":    masks,
            "image_id": self._image_ids[idx],
        }


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────
def build_dataloaders(
    csv_path:    Union[str, Path],
    data_root:   Union[str, Path],
    batch_size:  int = 32,
    num_workers: int = 4,
    pin_memory:  bool = True,
):
    """
    Build train and val DataLoaders.

    Parameters
    ----------
    csv_path   : path to unified_labels_preprocessed.csv
    data_root  : root folder containing the 'preprocessed/' directory
    batch_size : default 32 (plan specification)
    num_workers: default 4 (plan specification)
    pin_memory : default True (plan specification)

    Returns
    -------
    train_loader, val_loader  : torch.utils.data.DataLoader
    """
    train_ds = RetinalDataset(csv_path, data_root, split="train")
    val_ds   = RetinalDataset(csv_path, data_root, split="val")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader
