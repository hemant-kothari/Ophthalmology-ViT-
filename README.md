# Multi-Disease Retinal Screening System

A multi-label retinal fundus image classifier built on the RETFound foundation model. Takes a single fundus photograph as input and simultaneously screens for six retinal conditions, producing structured predictions suitable for downstream clinical reporting.

**Backbone:** RETFound (ViT-Large), pretrained on 1.6 million retinal images  
**Training corpus:** 13,254 fundus images across three public datasets  
**Outputs:** 5 binary disease heads + 1 ordinal DR severity head (CORAL regression)  
**External validation:** MESSIDOR-2 (held out entirely, never seen during training)

---

## Disease Heads

| # | Condition | Task | Datasets Contributing |
|---|-----------|------|-----------------------|
| 1 | DR Presence | Binary | RFMiD, ODIR-5K, APTOS |
| 2 | DR Severity (0–4) | Ordinal (CORAL) | APTOS only |
| 3 | Glaucoma | Binary | RFMiD (ODC proxy), ODIR-5K |
| 4 | AMD | Binary | RFMiD, ODIR-5K |
| 5 | Hypertensive Retinopathy | Binary | RFMiD, ODIR-5K |
| 6 | Normal / No Disease | Binary | RFMiD, ODIR-5K |

APTOS images are masked on all heads except DR Presence and DR Severity. APTOS grade 0 does not imply no other disease and must never contribute to the Normal head.

---

## Repository Structure

```
capstone_cv/
├── model+weights/
│   ├── RETFound_model/          # models_vit.py (from RETFound authors)
│   └── RETFound_weights/
│       └── RETFound_mae_natureCFP.pth
├── dataset/
│   ├── rfmid/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── odir5k/
│   │   └── preprocessed_images/
│   └── aptos2019/
│       └── train_images/
└── src/
    ├── label_harmonization.py   # Step 1 — build unified_labels.csv
    ├── batch_preprocess.py      # Step 2 — offline image preprocessing
    ├── dataset.py               # PyTorch Dataset and DataLoader
    ├── preprocessing.py         # Per-image preprocessing pipeline
    ├── model.py                 # RetinalScreeningModel definition
    ├── losses.py                # RetinalLoss (masked multi-head)
    ├── train.py                 # Two-stage training script
    ├── pos_weights.json         # BCE positive class weights (from label harmonization)
    ├── unified_labels.csv           # Output of label_harmonization.py
    └── unified_labels_preprocessed.csv  # Output of batch_preprocess.py
```

---

## Datasets

### Download

**RFMiD** — Retinal Fundus Multi-disease Image Dataset (3,200 images, 46 conditions)  
https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid  
Download all three split label CSVs: `RFMiD_Training_Labels.csv`, `RFMiD_Validation_Labels.csv`, `RFMiD_Testing_Labels.csv`, and the corresponding image folders.  
Place images under `dataset/rfmid/train/`, `dataset/rfmid/val/`, `dataset/rfmid/test/`.

**ODIR-5K** — Ocular Disease Intelligent Recognition (6,392 images, bilateral)  
https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k  
Place images under `dataset/odir5k/preprocessed_images/` and the annotation CSV as `odir_full_df.csv`.

**APTOS 2019** — Kaggle Diabetic Retinopathy Detection (3,662 images, DR grades 0–4)  
https://www.kaggle.com/datasets/mariaherrerot/aptos2019  
Place images under `dataset/aptos2019/train_images/` and the label CSV as `aptos_train.csv`.

### Dataset Summary

| Dataset | Images | Train Split | Val Split | Labels Used |
|---------|--------|-------------|-----------|-------------|
| RFMiD | 3,200 | 2,723 | 477 | DR, Glaucoma (ODC proxy), AMD, Hyp. Retinopathy, Normal |
| ODIR-5K | 6,392 | 5,440 | 952 | DR, Glaucoma, AMD, Hyp. Retinopathy, Normal |
| APTOS 2019 | 3,662 | 3,120 | 542 | DR Presence, DR Severity |
| **Total** | **13,254** | **11,283** | **1,971** | 6-head unified taxonomy |
| MESSIDOR-2 | ~1,700 | — | — | External test only, never trained |

The 85/15 train/val split is performed at patient level using multilabel stratified shuffling (`iterstrat`). For ODIR-5K, both eyes of a patient are always placed in the same split.

### Known Label Caveats

**RFMiD Glaucoma:** RFMiD has no direct glaucoma diagnosis column. Optic Disc Cupping (ODC) is used as a proxy. This is the primary structural hallmark of glaucoma but is not a clinical diagnosis. Treated as label noise in the methodology.

**ODIR Hypertensive Retinopathy:** The ODIR Hypertension label is derived from patient medical records, not from fundus image analysis. This is an imperfect but usable training signal.

**RFMiD Hypertensive Retinopathy:** Only 1 positive case across all 3,200 RFMiD images. This head is effectively ODIR-only for training.

---

## RETFound Weights

Download `RETFound_mae_natureCFP.pth` from the RETFound authors:  
https://github.com/rmaphoh/RETFound_MAE

Place the weights at `model+weights/RETFound_weights/RETFound_mae_natureCFP.pth`.  
Place `models_vit.py` (from the same repository) at `model+weights/RETFound_model/models_vit.py`.

---

## Requirements

```
torch>=2.0
torchvision
timm
opencv-python
numpy
pandas
scikit-learn
iterstrat          # pip install iterative-stratification
tqdm
Pillow
```

Install dependencies:

```bash
pip install torch torchvision timm opencv-python numpy pandas scikit-learn tqdm Pillow
pip install iterative-stratification
```

GPU with at least 7 GB VRAM is required for Stage 2 training. Gradient checkpointing is enabled by default and reduces activation memory by approximately 60%.

---

## Pipeline

Run the following steps in order. Each step produces outputs consumed by the next.

### Step 1 — Label Harmonization

Builds the unified multi-label CSV from the three raw dataset annotation files. Performs patient-level iterative stratified splitting (85/15), computes pos_weight values for each binary head, and writes `unified_labels.csv` and `pos_weights.json`.

Place the raw label CSVs in `src/` before running:
- `RFMiD_Training_Labels.csv`, `RFMiD_Validation_Labels.csv`, `RFMiD_Testing_Labels.csv`
- `aptos_train.csv`
- `odir_full_df.csv`

```bash
cd src
python label_harmonization.py
```

Outputs written to `src/`:
- `unified_labels.csv` — all 13,254 rows with harmonized labels, masks, and split assignments
- `train_labels.csv`, `val_labels.csv` — split subsets
- `pos_weights.json` — per-head BCE positive class weights

### Step 2 — Offline Batch Preprocessing

Applies preprocessing steps 1–4 to every image in the corpus. Step 5 (ImageNet normalization) is intentionally deferred to the DataLoader. Saves preprocessed images as uint8 PNGs under `preprocessed/` and writes `unified_labels_preprocessed.csv` with an added `preprocessed_path` column.

```bash
DATA_ROOT=/path/to/dataset OUT_ROOT=/path/to/dataset python batch_preprocess.py
```

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_ROOT` | `.` | Root containing `rfmid/`, `odir5k/`, `aptos2019/` |
| `OUT_ROOT` | `.` | Root where `preprocessed/` folder will be created |
| `LABELS_CSV` | `unified_labels.csv` | Path to label CSV from Step 1 |
| `NUM_WORKERS` | all CPUs | Number of parallel worker processes |

Outputs:
- `preprocessed/` — mirrored directory structure with processed PNGs
- `unified_labels_preprocessed.csv` — original CSV with `preprocessed_path` column added
- `preprocessing_failures.log` — any images that failed to process

The batch script uses `multiprocessing` with the `spawn` context to avoid OpenCV fork issues on Linux.

### Step 3 — Training

Two-stage fine-tuning using `train.py`. Requires `unified_labels_preprocessed.csv` and the `preprocessed/` image folder from Step 2.

```bash
cd src

# Run both stages sequentially (default)
python train.py \
  --csv ../dataset/unified_labels_preprocessed.csv \
  --data_root ../dataset \
  --pw pos_weights.json

# Run Stage 1 only
python train.py --stage 1 --csv ... --data_root ...

# Run Stage 2 only (loads best_stage1.pth automatically)
python train.py --stage 2 --csv ... --data_root ...
```

**CLI arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--csv` | `../data/unified_labels_preprocessed.csv` | Path to label CSV |
| `--data_root` | `../data` | Root containing `preprocessed/` |
| `--pw` | `pos_weights.json` | Path to pos_weights.json |
| `--ckpt_dir` | `checkpoints/` | Where to save checkpoints |
| `--stage` | `both` | `1`, `2`, or `both` |
| `--batch_size` | `32` | Batch size (Stage 1; Stage 2 uses 8 with accumulation) |
| `--num_workers` | `4` | DataLoader workers |
| `--proj_dim` | `512` | Shared projection dimension |
| `--dropout` | `0.1` | Dropout rate |
| `--label_smoothing` | `0.1` | Label smoothing epsilon for binary heads |
| `--head_weights` | `hyp_retinopathy=0.25` | Per-head loss multipliers (comma-separated `key=value`) |

**Stage 1 — Frozen backbone, heads only**  
Backbone is frozen. Only the shared projection and task heads are trained. AdamW with lr=1e-3, cosine decay, max 15 epochs, early stopping with patience 5 on validation loss. Brings heads to a stable initialization before any gradient enters the backbone.

**Stage 2 — Partial fine-tuning with LLRD**  
Loads the Stage 1 checkpoint. Unfreezes the last 8 of 24 ViT-Large blocks plus the backbone LayerNorm. Applies layer-wise learning rate decay (LLRD, factor 0.75) so earlier blocks receive lower learning rates than later ones. Effective batch size is 32 (batch_size=8, gradient accumulation over 4 steps). Linear warmup for 3 epochs followed by cosine decay. Gradient clipping at norm 1.0. Max 30 epochs, early stopping with patience 5 on composite score.

Model selection in Stage 2 uses a composite score:  
`score = mean_AUROC(dr_presence, glaucoma, amd, normal) + 0.25 * QWK`

Hypertensive retinopathy is excluded from the composite AUROC due to its low validation positive count and unreliable AUROC estimate.

Checkpoints saved to `checkpoints/best_stage1.pth` and `checkpoints/best_stage2.pth`.

---

## Architecture

```
Input [B, 3, 224, 224]
    |
RETFound ViT-Large backbone (1024-dim CLS token)
    |
Shared projection: Linear(1024→512) + LayerNorm + GELU
    |
    ├── head_dr_presence      Linear(512→1)           binary logit
    ├── head_glaucoma         Linear(512→1)           binary logit
    ├── head_amd              Linear(512→1)           binary logit
    ├── head_hyp_retinopathy  Linear(512→1)           binary logit
    ├── head_normal           Linear(512→1)           binary logit
    └── head_dr_severity      Linear(512→256)+GELU+Linear(256→4)   CORAL logits
```

**Loss function:** Masked multi-head loss. Each sample carries a per-head mask (0 or 1) derived from which dataset it came from. Loss contributions from masked heads are zeroed before averaging, so no dataset is penalized for labels it does not have.

Binary heads use BCE with logits + label smoothing (ε=0.1) + per-head positive class weighting (`pos_weights.json`).

DR severity head uses CORAL ordinal regression. The four output logits represent binary boundary decisions (grade > 0, > 1, > 2, > 3). Predicted grade is the count of boundary probabilities exceeding 0.5. Boundary losses are averaged (not summed) to keep the CORAL loss on the same scale as binary BCE losses.

---

## Preprocessing Pipeline

Applied identically to training, validation, and MESSIDOR-2 test images. Steps 1–4 are applied offline by `batch_preprocess.py` and saved as uint8 PNGs. Step 5 is applied at load time inside the DataLoader.

| Step | Operation | Details |
|------|-----------|---------|
| 1 | CLAHE | Applied to LAB L-channel (clip limit 2.0, 8×8 tile grid). Normalizes illumination across clinical sites. |
| 2a | Circular mask | Zero-fills pixels outside the detected fundus circle. Removes black borders and corner artifacts. |
| 2b | Square crop | Crops to the largest square centered on the fundus circle that fits within image boundaries. Prevents oval distortion when resizing non-square source images (RFMiD: 2000×1328, APTOS: 2000×1328). |
| 3 | Green channel emphasis | Blends original image (85%) with a green-channel-filled version (15%). Improves lesion contrast conservatively. |
| 4 | Resize | Bilinear resize to 224×224. |
| 5 | ImageNet normalization | Subtract mean [0.485, 0.456, 0.406], divide by std [0.229, 0.224, 0.225]. Applied at load time. |

Circle detection runs once per image and is shared between steps 2a and 2b to avoid redundant computation.

---

## Data Augmentation

Applied to training images only, never to validation or test images.

| Transform | Parameters | Rationale |
|-----------|------------|-----------|
| Horizontal flip | p=0.5 | No clinically meaningful L-R asymmetry in retinal pathology |
| Vertical flip | p=0.5 | Lesions appear at arbitrary orientations |
| Rotation | ±30°, bilinear, fill=0 | Optic disc–macula geometry preserved under small rotations |
| Color jitter | brightness=0.15, contrast=0.15, saturation=0.05, hue=0 | Simulates camera exposure variability; hue kept fixed to preserve hemorrhage/exudate color signatures |
| Gaussian blur | kernel=5×5, sigma=0.1–1.5, p=0.3 | Simulates minor focus variation across sites |
| Centre-biased crop | scale=0.80–1.00, min centre fraction=0.65 | Always retains central 65% of image; optic disc and macula are never fully removed |

---

## Evaluation Metrics

- **Binary heads:** AUROC per head, computed on masked valid samples only
- **DR severity:** Quadratic Weighted Kappa (QWK) between predicted and true grades
- **Composite model selection score:** `mean_AUROC(dr_presence, glaucoma, amd, normal) + 0.25 * QWK`
- **Per-source AUROC:** Computed per dataset (rfmid, odir, aptos) for diagnostic breakdown
- **External generalization:** MESSIDOR-2 AUROC, run once after training is complete

Validation heads with fewer than 30 positive samples (notably hypertensive retinopathy) have unreliable AUROC estimates and are reported with explicit sample size caveats.

---

## pos_weights.json

Positive class weights for binary BCE heads, computed as `neg_count / pos_count` on the training split. Recompute if dataset composition changes.

```json
{
  "dr_presence":     1.87,
  "glaucoma":       10.31,
  "amd":            18.91,
  "hyp_retinopathy": 45.92,
  "normal":          2.45
}
```

---

## Notes

- The RETFound backbone uses gradient checkpointing by default (`set_grad_checkpointing(enable=True)`). This reduces GPU memory usage by approximately 60% at the cost of approximately 20% slower training. Required for ViT-Large Stage 2 on a 7 GB GPU.
- Stage 2 unfreezes only the last 8 of 24 ViT-Large transformer blocks. Early blocks encode low-level structure from pretraining on 1.6 million images and provide little benefit when updated on 13,000 images.
- ODIR Cataract (C), Myopia (M), and Other (O) labels are dropped from the unified taxonomy. Cataract has no retinal fundus signature; Pathologic Myopia lacks cross-dataset counterparts; Other is noise.
- The preprocessing square crop step (2b) was added after the initial batch run revealed oval fundus distortion on RFMiD rectangular images (2000×1328 → ratio 0.664 without the crop).

---

## Results

Stage 2 best checkpoint (epoch 14).

**Composite score:** `mean_AUROC(dr_presence, glaucoma, amd, normal) + 0.25 * QWK`

| Metric | Value |
|--------|-------|
| Score (composite) | 1.0437 |
| mAUROC-4h (excl. hyp) | 0.8380 |
| QWK (DR severity) | 0.8226 |

**Per-head AUROC (validation set):**

| Head | AUROC |
|------|-------|
| DR Presence | 0.8766 |
| Glaucoma | 0.8769 |
| AMD | 0.8474 |
| Hyp. Retinopathy | 0.7664 |
| Normal | 0.7511 |

Note: hypertensive retinopathy AUROC is excluded from the composite score and should be interpreted cautiously given the low validation positive count (~200–300 positives, predominantly from ODIR).

**Per-source AUROC:**

| Head | APTOS | ODIR-5K | RFMiD |
|------|-------|---------|-------|
| DR Presence | 0.9900 | 0.6778 | 0.9351 |
| Glaucoma | — | 0.8788 | 0.8503 |
| AMD | — | 0.7942 | 0.9672 |
| Hyp. Retinopathy | — | 0.7073 | 0.6960 |
| Normal | — | 0.6887 | 0.9036 |

APTOS contributes only to DR heads by design (all other heads masked). The `—` entries reflect masked heads, not model failures.

The gap between ODIR and RFMiD on DR Presence (0.678 vs 0.935) is consistent with ODIR's Diabetes label being assigned from patient medical records rather than from fundus image findings, introducing label noise relative to RFMiD's direct image-level annotation. The gap on Normal (0.689 vs 0.904) likely reflects the same recording-level vs image-level label quality difference.

---

## Citation

If you use this codebase or the unified dataset split, please cite the original datasets:

- **RFMiD:** Pachade et al., "Retinal Fundus Multi-disease Image Dataset (RFMiD)", *Scientific Data*, 2021.
- **ODIR-5K:** Peking University International Competition on Ocular Disease Intelligent Recognition, 2019.
- **APTOS 2019:** Asia Pacific Tele-Ophthalmology Society Blindness Detection Challenge, Kaggle 2019.
- **RETFound:** Zhou et al., "A foundation model for generalizable disease detection from retinal images", *Nature*, 2023.
- **CORAL:** Cao et al., "Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation", *Pattern Recognition Letters*, 2020.
