"""
batch_preprocess.py
Offline Batch Preprocessing — Multi-Disease Retinal Screening System

─────────────────────────────────────────────────────────────
 HOW TO RUN
─────────────────────────────────────────────────────────────
 1. Put this file in the same directory as unified_labels.csv
    and preprocessing.py (or anywhere — set paths via env vars).

 2. Set DATA_ROOT to the folder that contains rfmid/, odir5k/,
    aptos2019/  as direct subfolders. Example:

    Your layout:
        /data/retinal/rfmid/train/
        /data/retinal/rfmid/val/
        /data/retinal/rfmid/test/
        /data/retinal/odir5k/preprocessed_images/
        /data/retinal/aptos2019/train_images/
        unified_labels.csv   ← from harmonization step

    Then run:
        DATA_ROOT=/data/retinal python batch_preprocess.py

    Or edit DATA_ROOT directly in the Configuration block below.

 3. Preprocessed images will appear under:
        ./preprocessed/rfmid/train/
        ./preprocessed/rfmid/val/
        ./preprocessed/rfmid/test/
        ./preprocessed/odir5k/preprocessed_images/
        ./preprocessed/aptos2019/train_images/
    Change OUT_ROOT to write them elsewhere.

 4. Outputs produced:
        preprocessing_failures.log          — any failed images
        unified_labels_preprocessed.csv     — original CSV +
                                              preprocessed_path column

 5. Tune workers if needed:
        NUM_WORKERS=8 DATA_ROOT=/data/retinal python batch_preprocess.py
─────────────────────────────────────────────────────────────


Applies preprocessing steps 1-4 to every image in the unified corpus:
    Step 1   CLAHE
    Step 2a  Circular mask
    Step 2b  Square crop (NEW in v2 — fixes oval distortion and edge-crop issues)
    Step 3   Green channel emphasis
    Step 4   Resize to 224x224

Step 5 (ImageNet normalization) is intentionally excluded — it is applied
inside the DataLoader at training time so we keep saved files as standard
uint8 PNGs that are easy to inspect visually.

Source folders (relative to DATA_ROOT):
    rfmid/train/          ← RFMiD training split  (images named 1.png, 2.png …)
    rfmid/val/            ← RFMiD validation split
    rfmid/test/           ← RFMiD test split
    odir5k/preprocessed_images/
    aptos2019/train_images/

Output: mirrored structure under OUT_ROOT:
    preprocessed/rfmid/train/
    preprocessed/rfmid/val/
    preprocessed/rfmid/test/
    preprocessed/odir5k/preprocessed_images/
    preprocessed/aptos2019/train_images/

Source of truth: unified_labels.csv — only images listed there are processed.

Outputs produced:
    preprocessed/  …              processed PNG images
    preprocessing_failures.log    filenames that failed, one per line
    unified_labels_preprocessed.csv  original CSV + 'preprocessed_path' column
                                      (relative to OUT_ROOT, for use in DataLoader)

Usage:
    # Basic (edit DATA_ROOT and OUT_ROOT below, or pass as env vars):
    python batch_preprocess.py

    # Override roots without editing the file:
    DATA_ROOT=/data/retinal OUT_ROOT=/data/retinal python batch_preprocess.py

    # Limit worker count (default: all logical CPUs):
    NUM_WORKERS=4 python batch_preprocess.py
"""

import os
import sys
import csv
import logging
import traceback
import multiprocessing as mp
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — edit these or set as environment variables
# ─────────────────────────────────────────────────────────────────────────────

# Root that contains rfmid/, odir5k/, aptos2019/
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "."))

# Root where preprocessed/ folder will be created
OUT_ROOT = Path(os.environ.get("OUT_ROOT", "."))

# Path to unified_labels.csv from the harmonization step
LABELS_CSV = Path(os.environ.get("LABELS_CSV", "unified_labels.csv"))

# Number of worker processes (default: all logical CPUs)
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", os.cpu_count() or 4))

# Image extensions to try when a filename has no extension (in priority order)
EXTENSION_CANDIDATES = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]

# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing steps 1–4 (inline — self-contained, no import from preprocessing.py)
#
# v2 correction: added _apply_square_crop between circular mask and green
# emphasis to fix two issues found after first batch run:
#   - RFMiD (2000x1328): direct resize produced oval circles (ratio 0.664)
#   - APTOS edge-clipped: resize cut into the fundus content
# ─────────────────────────────────────────────────────────────────────────────

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID  = (8, 8)
MASK_THRESHOLD   = 15
MASK_MORPH_SIZE  = 61
GREEN_ALPHA      = 0.85
GREEN_BETA       = 0.15
TARGET_SIZE      = (224, 224)


def _apply_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _detect_fundus_circle(img: np.ndarray):
    """Return (cx, cy, radius) of the detected fundus disc, or None."""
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


def _apply_circular_mask(img: np.ndarray, circle=None) -> np.ndarray:
    """Step 2a — zero-fill outside the detected fundus circle."""
    h, w = img.shape[:2]
    if circle is None:
        circle = _detect_fundus_circle(img)
    if circle is None:
        return img
    cx, cy, radius = circle
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(radius)), 255, -1)
    out = img.copy()
    out[mask == 0] = 0
    return out


def _apply_square_crop(img: np.ndarray, circle=None) -> np.ndarray:
    """
    Step 2b — crop to the largest square centred on the detected fundus circle
    that fits within image boundaries.

    Formula: half = min(radius, cx, W-cx, cy, H-cy)
    This guarantees a true square (no distortion) and stays within the image.
    For edge-clipped fundus images (APTOS), the image boundary is the binding
    constraint — correct behaviour, that fundus content was never present.
    """
    h, w = img.shape[:2]
    if circle is None:
        circle = _detect_fundus_circle(img)
    if circle is None:
        return img
    cx, cy, radius = circle
    half = int(min(radius, cx, w - cx, cy, h - cy))
    half = max(half, 1)
    cx_i, cy_i = int(round(cx)), int(round(cy))
    x1 = max(cx_i - half, 0)
    y1 = max(cy_i - half, 0)
    x2 = min(cx_i + half, w)
    y2 = min(cy_i + half, h)
    return img[y1:y2, x1:x2]


def _apply_green_emphasis(img: np.ndarray) -> np.ndarray:
    img_f = img.astype(np.float32)
    g = img_f[:, :, 1:2]
    green_fill = np.concatenate([g, g, g], axis=2)
    result = GREEN_ALPHA * img_f + GREEN_BETA * green_fill
    return np.clip(result, 0, 255).astype(np.uint8)


def _apply_resize(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)


def preprocess_steps_1_to_4(img_rgb: np.ndarray) -> np.ndarray:
    """
    Apply steps 1-4. Input and output: uint8 RGB [H,W,3].

    Step order: CLAHE -> circular mask -> square crop -> green emphasis -> resize
    Circle detection runs once and is shared between mask and crop steps.
    """
    img    = _apply_clahe(img_rgb)
    circle = _detect_fundus_circle(img)          # detect once, pass to both steps
    img    = _apply_circular_mask(img, circle)   # step 2a
    img    = _apply_square_crop(img, circle)     # step 2b (NEW)
    img    = _apply_green_emphasis(img)
    img    = _apply_resize(img)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Path resolution
# ─────────────────────────────────────────────────────────────────────────────

def resolve_source_path(row: dict, data_root: Path) -> Optional[Path]:
    """
    Map a unified_labels.csv row to the absolute source image path.

    RFMiD filenames are stored as 'train_N', 'val_N', 'test_N'.
    The prefix encodes the subfolder; the numeric suffix is the filename.
    E.g. 'train_42' → data_root/rfmid/train/42.<ext>

    APTOS filenames have no extension (e.g. '000c1434d8d7').
    Try EXTENSION_CANDIDATES in order.

    ODIR filenames include the extension (e.g. '0_right.jpg').
    """
    source   = row["source"]
    filename = row["filename"]

    if source == "rfmid":
        # filename format: '<split>_<id>'  e.g. 'train_1', 'val_640', 'test_3'
        parts = filename.split("_", 1)
        if len(parts) != 2:
            return None
        split_tag, img_id = parts[0], parts[1]
        subfolder = {"train": "train", "val": "val", "test": "test"}.get(split_tag)
        if subfolder is None:
            return None
        base_dir = data_root / "rfmid" / subfolder
        # Try extensions
        for ext in EXTENSION_CANDIDATES:
            candidate = base_dir / f"{img_id}{ext}"
            if candidate.exists():
                return candidate
        return None  # not found

    elif source == "aptos":
        base_dir = data_root / "aptos2019" / "train_images"
        for ext in EXTENSION_CANDIDATES:
            candidate = base_dir / f"{filename}{ext}"
            if candidate.exists():
                return candidate
        return None

    elif source == "odir":
        # filename already includes extension, e.g. '0_right.jpg'
        candidate = data_root / "odir5k" / "preprocessed_images" / filename
        if candidate.exists():
            return candidate
        return None

    return None


def resolve_output_path(row: dict, out_root: Path) -> Path:
    """
    Map a unified_labels.csv row to the output PNG path under out_root/preprocessed/.

    Output filenames always use .png regardless of input format.
    """
    source   = row["source"]
    filename = row["filename"]
    preproc_root = out_root / "preprocessed"

    if source == "rfmid":
        parts = filename.split("_", 1)
        split_tag, img_id = parts[0], parts[1]
        subfolder = {"train": "train", "val": "val", "test": "test"}[split_tag]
        return preproc_root / "rfmid" / subfolder / f"{img_id}.png"

    elif source == "aptos":
        return preproc_root / "aptos2019" / "train_images" / f"{filename}.png"

    elif source == "odir":
        stem = Path(filename).stem  # strip .jpg
        return preproc_root / "odir5k" / "preprocessed_images" / f"{stem}.png"

    raise ValueError(f"Unknown source: {source}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-image worker (runs in subprocess)
# ─────────────────────────────────────────────────────────────────────────────

def _worker(args: tuple) -> dict:
    """
    Process one image. Returns a result dict with keys:
        ok        bool
        image_id  str
        out_path  str (relative to out_root) — only when ok=True
        error     str — only when ok=False
    """
    row, data_root_str, out_root_str = args
    data_root = Path(data_root_str)
    out_root  = Path(out_root_str)

    image_id = row["image_id"]

    try:
        src_path = resolve_source_path(row, data_root)
        if src_path is None:
            return {
                "ok": False,
                "image_id": image_id,
                "error": f"Source file not found for row: source={row['source']} filename={row['filename']}",
            }

        # Load (OpenCV reads BGR → convert to RGB)
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            return {
                "ok": False,
                "image_id": image_id,
                "error": f"cv2.imread returned None for: {src_path}",
            }
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Apply steps 1–4
        processed = preprocess_steps_1_to_4(img_rgb)

        # Save as PNG
        out_path = resolve_output_path(row, out_root)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert RGB → BGR for OpenCV imwrite
        success = cv2.imwrite(str(out_path), cv2.cvtColor(processed, cv2.COLOR_RGB2BGR))
        if not success:
            return {
                "ok": False,
                "image_id": image_id,
                "error": f"cv2.imwrite failed for: {out_path}",
            }

        return {
            "ok": True,
            "image_id": image_id,
            "out_path": str(out_path.relative_to(out_root)),
        }

    except Exception:
        return {
            "ok": False,
            "image_id": image_id,
            "error": traceback.format_exc().strip().split("\n")[-1],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 68)
    print("Offline Batch Preprocessing — Retinal Screening System")
    print("=" * 68)
    print(f"  DATA_ROOT   : {DATA_ROOT.resolve()}")
    print(f"  OUT_ROOT    : {OUT_ROOT.resolve()}")
    print(f"  LABELS_CSV  : {LABELS_CSV.resolve()}")
    print(f"  NUM_WORKERS : {NUM_WORKERS}")
    print()

    # ── Load CSV ──────────────────────────────────────────────────────────────
    if not LABELS_CSV.exists():
        print(f"ERROR: labels CSV not found: {LABELS_CSV}")
        sys.exit(1)

    df = pd.read_csv(LABELS_CSV)
    print(f"  Images in CSV : {len(df)}")
    print(f"  By source     : {df['source'].value_counts().to_dict()}")
    print()

    rows = df.to_dict(orient="records")

    # ── Prepare worker args ───────────────────────────────────────────────────
    worker_args = [
        (row, str(DATA_ROOT), str(OUT_ROOT))
        for row in rows
    ]

    # ── Run with multiprocessing ──────────────────────────────────────────────
    results      = []
    failures     = []

    # Use 'spawn' context explicitly to avoid OpenCV fork issues on some Linux systems
    ctx = mp.get_context("spawn")

    print(f"  Processing {len(rows)} images across {NUM_WORKERS} workers...\n")

    with ctx.Pool(processes=NUM_WORKERS) as pool:
        with tqdm(
            total=len(rows),
            unit="img",
            dynamic_ncols=True,
            desc="Preprocessing",
            smoothing=0.05,
        ) as pbar:
            for result in pool.imap_unordered(_worker, worker_args, chunksize=32):
                results.append(result)
                if not result["ok"]:
                    failures.append(result)
                pbar.update(1)
                # Live failure counter in postfix
                if failures:
                    pbar.set_postfix({"failures": len(failures)}, refresh=False)

    # ── Write failure log ─────────────────────────────────────────────────────
    failure_log = OUT_ROOT / "preprocessing_failures.log"
    if failures:
        with open(failure_log, "w") as f:
            f.write(f"# Preprocessing failures — {len(failures)} images\n")
            f.write(f"# Format: image_id | error\n\n")
            for r in failures:
                f.write(f"{r['image_id']} | {r['error']}\n")
        print(f"\n  Failures logged to: {failure_log}")
    else:
        # Write an empty log so the file always exists
        with open(failure_log, "w") as f:
            f.write("# No failures.\n")

    # ── Update CSV with preprocessed paths ───────────────────────────────────
    out_path_map = {r["image_id"]: r["out_path"] for r in results if r["ok"]}
    df["preprocessed_path"] = df["image_id"].map(out_path_map)

    out_csv = OUT_ROOT / "unified_labels_preprocessed.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Updated CSV  : {out_csv}")

    # ── Final report ──────────────────────────────────────────────────────────
    n_ok      = sum(1 for r in results if r["ok"])
    n_fail    = len(failures)
    n_total   = len(rows)

    print()
    print("=" * 68)
    print("FINAL REPORT")
    print("=" * 68)
    print(f"  Total images in CSV  : {n_total}")
    print(f"  Successfully processed: {n_ok}  ({n_ok/n_total*100:.1f}%)")
    print(f"  Failed               : {n_fail}")

    if n_fail > 0:
        print(f"\n  First 10 failures:")
        for r in failures[:10]:
            print(f"    [{r['image_id']}] {r['error']}")
        if n_fail > 10:
            print(f"    … and {n_fail - 10} more (see {failure_log})")

    # Per-source breakdown
    print()
    src_ok   = {}
    src_fail = {}
    for r in results:
        # Recover source from image_id prefix
        if r["image_id"].startswith(("train_", "val_", "test_")):
            src = "rfmid"
        elif len(r["image_id"]) == 12 and "_" not in r["image_id"]:
            src = "aptos"
        else:
            src = "odir"
        if r["ok"]:
            src_ok[src]   = src_ok.get(src, 0) + 1
        else:
            src_fail[src] = src_fail.get(src, 0) + 1

    print("  Per-source results:")
    for src in ["rfmid", "aptos", "odir"]:
        ok   = src_ok.get(src, 0)
        fail = src_fail.get(src, 0)
        print(f"    {src:8s}  ok={ok:5d}  failed={fail}")

    print()
    if n_fail == 0:
        print("  ✓ All images processed successfully.")
    else:
        pct_ok = n_ok / n_total * 100
        if pct_ok >= 99.0:
            print(f"  ✓ {pct_ok:.1f}% success rate. Check failures log for details.")
        else:
            print(f"  ⚠  {pct_ok:.1f}% success rate — investigate failures before training.")

    print()
    print(f"  Output directory : {(OUT_ROOT / 'preprocessed').resolve()}")
    print(f"  Failure log      : {failure_log.resolve()}")
    print(f"  Updated CSV      : {out_csv.resolve()}")
    print()


if __name__ == "__main__":
    main()
