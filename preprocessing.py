"""
preprocessing.py
Multi-Disease Retinal Screening System — Preprocessing Pipeline

Applies the locked pipeline (5 steps, step 2 has two sub-steps):
    Step 1   CLAHE              — illumination normalization (LAB L-channel, before resize)
    Step 2a  Circular mask      — remove black borders and corner artifacts
    Step 2b  Square crop        — crop to largest square containing the detected fundus
                                  circle, clamped to image bounds; eliminates aspect-ratio
                                  distortion when resizing non-square rectangular images
    Step 3   Green channel emphasis — conservative lesion contrast boost
    Step 4   Resize to 224x224
    Step 5   ImageNet normalization — mean/std as required by RETFound backbone

This function is IDENTICAL for training, validation, and MESSIDOR-2 test images.
Any deviation between train and test preprocessing constitutes an evaluation error.

Correction history:
    v1  Initial implementation — direct resize caused oval distortion on RFMiD
        (2000x1328 rectangle → circle squashed to 0.664 oval ratio) and cropping
        on APTOS edge-clipped images. Fixed in v2.
    v2  Added Step 2b (square crop) between circular mask and green emphasis.
        Crop formula: side = min(2*r, 2*min(cx,W-cx), 2*min(cy,H-cy))
        This is the largest square that (a) spans the full fundus diameter and
        (b) stays within image boundaries. For edge-clipped images (APTOS),
        the image boundary is the binding constraint — correct behaviour.

Usage:
    from preprocessing import preprocess_fundus
    tensor = preprocess_fundus("path/to/image.jpg")  # -> torch.Tensor [3, 224, 224], float32

    # For batch use with dataset loader, pass return_numpy=True to skip torch conversion
    arr = preprocess_fundus("path/to/image.jpg", return_numpy=True)  # -> np.ndarray [224, 224, 3]
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union

# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------

# Step 1 — CLAHE parameters
CLAHE_CLIP_LIMIT  = 2.0
CLAHE_TILE_GRID   = (8, 8)

# Step 2 — Circular mask parameters
MASK_THRESHOLD    = 15      # pixels below this treated as black border
MASK_MORPH_SIZE   = 61      # morphological close kernel (fills dark macula in APTOS)

# Step 3 — Green channel emphasis
GREEN_ALPHA       = 0.85    # weight on original image  (conservative — avoids distorting
GREEN_BETA        = 0.15    # weight on green-channel-filled image   RFMiD yellow-green cast)

# Step 4 — Resize
TARGET_SIZE       = (224, 224)

# Step 5 — ImageNet normalization (required by RETFound; weights init from ImageNet backbone)
IMAGENET_MEAN     = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD      = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ------------------------------------------------------------------------------
# Internal helper
# ------------------------------------------------------------------------------

def _detect_fundus_circle(img: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """
    Detect the fundus disc as a circle in the image.

    Returns (cx, cy, radius) or None if no contour found (degenerate image).

    Used internally by both apply_circular_mask and apply_square_crop so that
    circle detection runs only once per image despite two downstream consumers.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, MASK_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (MASK_MORPH_SIZE, MASK_MORPH_SIZE))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    return cx, cy, radius


# ------------------------------------------------------------------------------
# Individual step functions (exported for verification script and DataLoader)
# ------------------------------------------------------------------------------

def apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Step 1 — CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Applied in LAB color space on the L (luminance) channel only.
    Normalises illumination variation across clinical sites and camera settings
    without distorting hue/saturation relationships encoding diagnostic color
    information (e.g. haemorrhage redness).

    Input/output: uint8 RGB image, same shape as input.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def apply_circular_mask(img: np.ndarray,
                        circle: Optional[Tuple[float, float, float]] = None
                        ) -> np.ndarray:
    """
    Step 2a — Circular mask: zero-fill everything outside the detected fundus circle.

    Parameters
    ----------
    img    : uint8 RGB image.
    circle : optional (cx, cy, radius) from _detect_fundus_circle. If None,
             detection is run internally. Pass the pre-computed value from
             preprocess_fundus to avoid running detection twice.

    Robust across:
    - APTOS: dark, underexposed, large irregular borders, edge-clipped circle
    - RFMiD: rectangular with large black borders, corner artifact
    - ODIR:  512x512 with thin uniform border
    - MESSIDOR-2: similar rectangular format to APTOS/RFMiD

    The fitted circle may extend beyond the image frame for edge-clipped images
    (APTOS). Drawing it on a same-size canvas clips naturally to image bounds —
    this is correct behaviour.

    Fallback: if no contour found, returns image unchanged with a warning.

    Input/output: uint8 RGB image, same shape as input.
    """
    h, w = img.shape[:2]

    if circle is None:
        circle = _detect_fundus_circle(img)

    if circle is None:
        import warnings
        warnings.warn("Circular mask: no contour found. Returning image unchanged.")
        return img

    cx, cy, radius = circle
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(radius)), 255, -1)
    masked = img.copy()
    masked[mask == 0] = 0
    return masked


def apply_square_crop(img: np.ndarray,
                      circle: Optional[Tuple[float, float, float]] = None
                      ) -> np.ndarray:
    """
    Step 2b — Square crop: crop to the largest square centred on the fundus
    circle that fits within the image boundaries.

    This step is REQUIRED before resize to prevent aspect-ratio distortion.
    Without it, non-square source images (RFMiD 2000x1328, APTOS 2000x1328)
    produce oval fundus circles after resize to 224x224 square.

    Crop formula:
        side = min(2*radius,           <- span the full fundus diameter
                   2*min(cx, W-cx),    <- don't exceed left/right image edge
                   2*min(cy, H-cy))    <- don't exceed top/bottom image edge

    This is the maximum square that is simultaneously:
    (a) large enough to contain the full detected fundus, and
    (b) entirely within the image frame.

    For APTOS (edge-clipped fundus): the H-edge constraint is binding, so the
    crop is smaller than 2*radius. This is correct — the missing fundus was
    never in the image.

    Fallback: if circle detection fails, returns the image unchanged.

    Parameters
    ----------
    img    : uint8 RGB image (after apply_circular_mask).
    circle : optional (cx, cy, radius) from _detect_fundus_circle.

    Input/output: uint8 RGB image, cropped to square.
    """
    h, w = img.shape[:2]

    if circle is None:
        circle = _detect_fundus_circle(img)

    if circle is None:
        import warnings
        warnings.warn("Square crop: no contour found. Returning image unchanged.")
        return img

    cx, cy, radius = circle

    # Largest square fitting (a) the fundus diameter and (b) image boundaries
    half = int(min(
        radius,
        cx,           # distance to left edge
        w - cx,       # distance to right edge
        cy,           # distance to top edge
        h - cy,       # distance to bottom edge
    ))
    half = max(half, 1)  # guard against degenerate zero-size crop

    cx_i, cy_i = int(round(cx)), int(round(cy))
    x1 = max(cx_i - half, 0)
    y1 = max(cy_i - half, 0)
    x2 = min(cx_i + half, w)
    y2 = min(cy_i + half, h)

    return img[y1:y2, x1:x2]


def apply_green_emphasis(img: np.ndarray) -> np.ndarray:
    """
    Step 3 — Conservative green channel emphasis.

    Retinal lesions (haemorrhages, exudates, neovascularisation) have the
    highest contrast in the green channel of RGB fundus images.

    Implementation: blend original image (85%) with a version where all three
    channels are replaced by the green channel (15%). Gently nudges the
    representation toward green-channel contrast without aggressive hue distortion.

    Why conservative (15% blend):
    - RFMiD images already have a strong yellow-green cast; aggressive boosting
      would saturate the channel and lose diagnostic information.
    - 15% is detectable by the model without altering haemorrhage/exudate appearance.

    Input/output: uint8 RGB image, same shape as input.
    """
    img_f = img.astype(np.float32)
    g = img_f[:, :, 1:2]
    green_fill = np.concatenate([g, g, g], axis=2)
    result = GREEN_ALPHA * img_f + GREEN_BETA * green_fill
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_resize(img: np.ndarray) -> np.ndarray:
    """
    Step 4 — Resize to TARGET_SIZE (224x224).

    Uses bilinear interpolation (INTER_LINEAR). Input must be square after
    Step 2b (apply_square_crop) — see correction history in module docstring.

    Input: uint8 RGB image, square spatial size.
    Output: uint8 RGB image, 224x224.
    """
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)


def apply_imagenet_normalization(img: np.ndarray) -> np.ndarray:
    """
    Step 5 — ImageNet normalization (float32, channel-last).

    Subtracts ImageNet mean and divides by ImageNet std per channel.
    Required because RETFound backbone weights were initialised from an
    ImageNet-pretrained ViT.

    Input:  uint8 RGB image [H, W, 3], values 0-255.
    Output: float32 [H, W, 3], approximately N(0,1) per channel.
    """
    img_f = img.astype(np.float32) / 255.0
    return (img_f - IMAGENET_MEAN) / IMAGENET_STD


# ------------------------------------------------------------------------------
# Main public function
# ------------------------------------------------------------------------------

def preprocess_fundus(
    image_path: Union[str, Path],
    return_numpy: bool = False,
):
    """
    Full locked preprocessing pipeline for a single fundus image.

    Steps (exact order, no variation):
        1.  CLAHE on LAB L-channel (before resize)
        2a. Circular mask (remove black borders and corner artifacts)
        2b. Square crop (prevent oval distortion on non-square source images)
        3.  Green channel emphasis (conservative blend)
        4.  Resize to 224x224
        5.  ImageNet normalization

    Circle detection (_detect_fundus_circle) runs once and is shared between
    Steps 2a and 2b to avoid processing the image twice.

    Parameters
    ----------
    image_path : str or Path
    return_numpy : bool, default False
        False -> torch.Tensor [3, 224, 224] float32 (CHW)
        True  -> np.ndarray  [224, 224, 3] float32 (HWC)

    Raises
    ------
    FileNotFoundError  if image_path does not exist.
    ValueError         if the image cannot be decoded.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Failed to decode image: {image_path}")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Step 1
    img = apply_clahe(img)

    # Detect circle once — shared by steps 2a and 2b
    circle = _detect_fundus_circle(img)

    # Step 2a — mask border
    img = apply_circular_mask(img, circle=circle)

    # Step 2b — square crop (NEW — fixes oval distortion and edge-crop issues)
    img = apply_square_crop(img, circle=circle)

    # Step 3
    img = apply_green_emphasis(img)

    # Step 4
    img = apply_resize(img)

    # Step 5 (returns float32)
    img = apply_imagenet_normalization(img)

    if return_numpy:
        return img  # [224, 224, 3] float32

    import torch
    return torch.from_numpy(img.transpose(2, 0, 1))  # [3, 224, 224] float32
