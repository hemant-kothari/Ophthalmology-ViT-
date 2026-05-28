"""
Label Harmonization & Patient-Level Stratified Split
Multi-Disease Retinal Screening System — Capstone Project

Unified 6-head taxonomy:
  dr_presence      | binary  | RFMiD + ODIR + APTOS
  dr_severity      | ordinal | APTOS ONLY (0–4 CORAL)
  glaucoma         | binary  | RFMiD (ODC proxy) + ODIR (G label)
  amd              | binary  | RFMiD (ARMD) + ODIR (A label)
  hyp_retinopathy  | binary  | RFMiD (HR, 1 positive only) + ODIR (H label)
  normal           | binary  | RFMiD (Disease_Risk==0) + ODIR (N label)

Mask convention: 1 = valid label (use in loss), 0 = masked (skip in loss)
APTOS masks: only dr_presence and dr_severity are valid; all others = 0.
RFMiD masks: all heads valid EXCEPT dr_severity (no grade info).
ODIR masks:  all heads valid EXCEPT dr_severity (no grade info).

Split: 85% train / 15% val
Method: Patient-level iterative multilabel stratification (iterstrat).
ODIR bilateral constraint: both eyes of a patient are always in the same split.
"""

import pandas as pd
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42

# ─────────────────────────────────────────────────────────────────────────────
# 1. RFMID — pool all three splits, build unified rows
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1 — Loading and harmonizing RFMiD")
print("=" * 70)

rfmid_parts = []
split_tags = {"Training": "train", "Validation": "val", "Testing": "test"}
for split, tag in split_tags.items():
    df = pd.read_csv(f"/mnt/user-data/uploads/RFMiD_{split}_Labels.csv")
    # IDs restart from 1 in each file — namespace to make globally unique
    df["global_id"] = f"{tag}_" + df["ID"].astype(str)
    rfmid_parts.append(df)
    print(f"  RFMiD {split}: {len(df)} images  (ID range {df['ID'].min()}–{df['ID'].max()})")

rfmid_raw = pd.concat(rfmid_parts, ignore_index=True)
print(f"  RFMiD POOLED: {len(rfmid_raw)} images (IDs namespaced by split — no deduplication needed)")
print(f"  NOTE: IDs are per-file image indices, NOT global patient IDs. Namespaced correctly.")

# Map to unified taxonomy
# Glaucoma proxy: ODC (Optic Disc Cupping)
# HR has only 1 positive across all 3200 images — included but flagged
# Normal: Disease_Risk == 0 (confirmed: all condition cols are 0 when Disease_Risk=0)
rfmid = pd.DataFrame({
    "image_id":       rfmid_raw["global_id"],
    "patient_id":     rfmid_raw["global_id"],   # 1 image per patient in RFMiD
    "source":         "rfmid",
    "filename":       rfmid_raw["global_id"],   # actual filenames resolved at load time

    # Labels
    "dr_presence":    rfmid_raw["DR"].astype(int),
    "dr_severity":    -1,                             # unknown, masked
    "glaucoma":       rfmid_raw["ODC"].astype(int),   # ODC proxy — documented caveat
    "amd":            rfmid_raw["ARMD"].astype(int),
    "hyp_retinopathy":rfmid_raw["HR"].astype(int),    # only 1 positive — flagged
    "normal":         (rfmid_raw["Disease_Risk"] == 0).astype(int),

    # Masks: dr_severity masked (no grade), all others valid
    "mask_dr_presence":    1,
    "mask_dr_severity":    0,
    "mask_glaucoma":       1,
    "mask_amd":            1,
    "mask_hyp_retinopathy":1,
    "mask_normal":         1,
})

print(f"\n  RFMiD harmonized: {len(rfmid)} rows")
print(f"  Positives — dr_presence: {rfmid.dr_presence.sum()}, glaucoma (ODC): {rfmid.glaucoma.sum()}, "
      f"amd: {rfmid.amd.sum()}, hyp_ret: {rfmid.hyp_retinopathy.sum()}, normal: {rfmid.normal.sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. APTOS — DR presence + DR severity only
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2 — Loading and harmonizing APTOS 2019")
print("=" * 70)

aptos_raw = pd.read_csv("/mnt/user-data/uploads/aptos_train.csv")
print(f"  APTOS total: {len(aptos_raw)} images")
print(f"  Grade distribution:\n{aptos_raw['diagnosis'].value_counts().sort_index().to_string()}")

# Each id_code is treated as a unique patient (no bilateral, no patient linkage)
aptos = pd.DataFrame({
    "image_id":       aptos_raw["id_code"],
    "patient_id":     aptos_raw["id_code"],   # 1 image = 1 patient for APTOS

    "source":         "aptos",
    "filename":       aptos_raw["id_code"],

    # Labels
    "dr_presence":    (aptos_raw["diagnosis"] > 0).astype(int),
    "dr_severity":    aptos_raw["diagnosis"].astype(int),
    "glaucoma":       -1,
    "amd":            -1,
    "hyp_retinopathy":-1,
    "normal":         -1,  # grade 0 ≠ Normal — explicitly masked

    # Masks: ONLY dr_presence and dr_severity valid for APTOS
    "mask_dr_presence":    1,
    "mask_dr_severity":    1,
    "mask_glaucoma":       0,
    "mask_amd":            0,
    "mask_hyp_retinopathy":0,
    "mask_normal":         0,
})

print(f"\n  APTOS harmonized: {len(aptos)} rows")
print(f"  dr_presence positives: {aptos.dr_presence.sum()} / {len(aptos)}")
print(f"  dr_severity distribution: {aptos.dr_severity.value_counts().sort_index().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. ODIR-5K — Drop Cataract (C), Myopia (M), Other (O)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3 — Loading and harmonizing ODIR-5K")
print("=" * 70)

odir_raw = pd.read_csv("/mnt/user-data/uploads/odir_full_df.csv")
print(f"  ODIR total images: {len(odir_raw)}")
print(f"  Unique patients: {odir_raw['ID'].nunique()}")

# Bilateral structure: ID = patient ID, each patient has up to 2 rows (left+right)
# For the mask: images that are 'Normal' in one eye but have disease in the other
# are still valid — labels are per-image (derived from patient-level ODIR labels applied to both eyes)
# This is the standard ODIR setup — patient-level labels applied to each image
bilateral_counts = odir_raw["ID"].value_counts()
print(f"  Patients with 2 images: {(bilateral_counts==2).sum()}")
print(f"  Patients with 1 image (broken pair): {(bilateral_counts==1).sum()}")

# ODIR label mapping to unified taxonomy:
# D → dr_presence (binary; no severity grade available)
# G → glaucoma
# A → amd
# H → hyp_retinopathy (patient medical record label, documented imperfect mapping)
# N → normal
# C, M, O → DROPPED
odir = pd.DataFrame({
    "image_id":       odir_raw["ID"].astype(str) + "_" + odir_raw["filename"].str.split(".").str[0].str.split("_").str[-1],
    "patient_id":     odir_raw["ID"].astype(str),   # bilateral: same patient_id for left+right

    "source":         "odir",
    "filename":       odir_raw["filename"],

    # Labels
    "dr_presence":    odir_raw["D"].astype(int),
    "dr_severity":    -1,                             # no grade, masked
    "glaucoma":       odir_raw["G"].astype(int),
    "amd":            odir_raw["A"].astype(int),
    "hyp_retinopathy":odir_raw["H"].astype(int),      # documented caveat: from medical records
    "normal":         odir_raw["N"].astype(int),

    # Masks: dr_severity masked, all others valid
    "mask_dr_presence":    1,
    "mask_dr_severity":    0,
    "mask_glaucoma":       1,
    "mask_amd":            1,
    "mask_hyp_retinopathy":1,
    "mask_normal":         1,
})

print(f"\n  ODIR harmonized: {len(odir)} rows")
print(f"  Positives — dr_presence: {odir.dr_presence.sum()}, glaucoma: {odir.glaucoma.sum()}, "
      f"amd: {odir.amd.sum()}, hyp_ret: {odir.hyp_retinopathy.sum()}, normal: {odir.normal.sum()}")
print(f"  Dropped: Cataract (C={odir_raw['C'].sum()}), Myopia (M={odir_raw['M'].sum()}), "
      f"Other (O={odir_raw['O'].sum()})")

# ─────────────────────────────────────────────────────────────────────────────
# 4. COMBINE into unified dataframe
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 4 — Building unified dataframe")
print("=" * 70)

unified = pd.concat([rfmid, aptos, odir], ignore_index=True)
print(f"  Total images: {len(unified)}")
print(f"  By source: {unified['source'].value_counts().to_dict()}")

# Sanity check: no overlap between patient_ids across datasets
# (they're namespaced by source via content, but let's verify)
# patient_id namespace: rfmid already namespaced via split tag (train_/val_/test_)
# ODIR and APTOS need dataset prefix to avoid collision with rfmid numeric suffixes
unified.loc[unified["source"]=="aptos", "patient_id"] = "aptos_" + unified.loc[unified["source"]=="aptos", "patient_id"]
unified.loc[unified["source"]=="odir",  "patient_id"] = "odir_"  + unified.loc[unified["source"]=="odir",  "patient_id"]

print(f"  Unique patients: {unified['patient_id'].nunique()}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. PATIENT-LEVEL ITERATIVE STRATIFIED SPLIT (85:15)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 5 — Patient-level 85:15 iterative stratified split")
print("=" * 70)

# Build patient-level label matrix for stratification
# For patients with multiple images (ODIR bilateral), aggregate by OR (union)
# Stratify on 5 binary heads only (dr_severity is ordinal, dr_presence covers APTOS)
STRAT_HEADS = ["dr_presence", "glaucoma", "amd", "hyp_retinopathy", "normal"]

# For each patient, compute patient-level label = max across their images
# (OR for binary: if any image is positive, patient is positive)
# Use only heads where mask=1 (to not count -1 values)
def patient_label(group, head):
    mask_col = f"mask_{head}"
    valid = group[group[mask_col] == 1][head]
    if len(valid) == 0:
        return 0  # patient has no valid label for this head → treat as 0 for stratification
    return int(valid.max())  # OR: positive if any image is positive

patient_df = unified.groupby("patient_id").apply(
    lambda g: pd.Series({head: patient_label(g, head) for head in STRAT_HEADS}),
    include_groups=False
).reset_index()

print(f"  Patient-level label matrix: {len(patient_df)} patients × {len(STRAT_HEADS)} heads")
print(f"  Patient-level positives per head:")
for head in STRAT_HEADS:
    print(f"    {head:20s}: {patient_df[head].sum():5d} / {len(patient_df)}")

# Run MultilabelStratifiedShuffleSplit
X_dummy = np.zeros((len(patient_df), 1))
y = patient_df[STRAT_HEADS].values

msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
train_idx, val_idx = next(msss.split(X_dummy, y))

train_patients = set(patient_df.iloc[train_idx]["patient_id"])
val_patients   = set(patient_df.iloc[val_idx]["patient_id"])

print(f"\n  Train patients: {len(train_patients)}")
print(f"  Val patients:   {len(val_patients)}")

# Assign split to unified dataframe
unified["split"] = unified["patient_id"].apply(
    lambda pid: "train" if pid in train_patients else "val"
)

train_df = unified[unified["split"] == "train"].copy()
val_df   = unified[unified["split"] == "val"].copy()

print(f"\n  Train images: {len(train_df)}")
print(f"  Val images:   {len(val_df)}")
print(f"  Actual train ratio: {len(train_df)/len(unified):.3f}")
print(f"  Actual val ratio:   {len(val_df)/len(unified):.3f}")

# Verify ODIR bilateral constraint
print("\n  Verifying ODIR bilateral split constraint...")
odir_unified = unified[unified["source"] == "odir"].copy()
odir_patient_splits = odir_unified.groupby("patient_id")["split"].nunique()
violated = odir_patient_splits[odir_patient_splits > 1]
if len(violated) == 0:
    print("  ✓ ODIR bilateral constraint satisfied — no patient split across train/val")
else:
    print(f"  ✗ VIOLATION: {len(violated)} ODIR patients have images in both splits!")
    print(f"    Affected patients: {violated.index.tolist()}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. LABEL DISTRIBUTION REPORT + pos_weight VALUES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 6 — Label distribution report & pos_weight computation")
print("=" * 70)

BINARY_HEADS = ["dr_presence", "glaucoma", "amd", "hyp_retinopathy", "normal"]

print(f"\n{'Head':<22} {'Train Pos':>10} {'Train Neg':>10} {'Train Total':>12} {'Val Pos':>8} {'Val Neg':>8} {'Val Total':>10} {'pos_weight':>12} {'Val Flag'}")
print("-" * 110)

pos_weights = {}
val_flags   = []

for head in BINARY_HEADS:
    mask_col = f"mask_{head}"

    t_valid = train_df[train_df[mask_col] == 1]
    v_valid = val_df[val_df[mask_col] == 1]

    t_pos = int(t_valid[head].sum())
    t_neg = int((t_valid[head] == 0).sum())
    t_tot = t_pos + t_neg

    v_pos = int(v_valid[head].sum())
    v_neg = int((v_valid[head] == 0).sum())
    v_tot = v_pos + v_neg

    # pos_weight = neg / pos (for BCE with logits imbalance correction)
    pw = round(t_neg / t_pos, 2) if t_pos > 0 else float("inf")
    pos_weights[head] = pw

    # Flag if val positives < 30
    flag = "⚠ UNRELIABLE AUROC" if v_pos < 30 else "✓"
    if v_pos < 30:
        val_flags.append((head, v_pos))

    print(f"  {head:<20} {t_pos:>10} {t_neg:>10} {t_tot:>12} {v_pos:>8} {v_neg:>8} {v_tot:>10} {pw:>12} {flag}")

# DR Severity (ordinal, APTOS only)
print()
t_aptos = train_df[train_df["source"] == "aptos"]
v_aptos = val_df[val_df["source"] == "aptos"]
print(f"  DR Severity (CORAL, APTOS only):")
print(f"    Train APTOS images: {len(t_aptos)}")
print(f"    Val   APTOS images: {len(v_aptos)}")
print(f"    Train grade distribution: {t_aptos['dr_severity'].value_counts().sort_index().to_dict()}")
print(f"    Val   grade distribution: {v_aptos['dr_severity'].value_counts().sort_index().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. SOURCE BREAKDOWN PER SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 7 — Source breakdown per split")
print("=" * 70)
print("\n  Train:")
print(train_df["source"].value_counts().to_string())
print("\n  Val:")
print(val_df["source"].value_counts().to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 8. FLAGS AND WARNINGS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 8 — Flags & warnings")
print("=" * 70)

print("""
  [FLAG 1 — RFMiD Hypertensive Retinopathy]
  RFMiD HR column has only 1 positive across all 3,200 images.
  Hypertensive Retinopathy is effectively ODIR-only for training.
  This head will have very few total positives (~200–300).
  Expect unreliable AUROC unless ODIR H label is well-distributed.
  In the methodology: document this as a known data limitation.

  [FLAG 2 — RFMiD Glaucoma Proxy]
  RFMiD has no direct Glaucoma diagnosis label.
  ODC (Optic Disc Cupping) is used as the proxy — it is the primary
  structural hallmark of glaucoma but is not equivalent to a clinical
  diagnosis. Document this mapping explicitly in the methodology section.
  Impact: glaucoma head on RFMiD images is trained on a proxy label,
  which may introduce label noise relative to ODIR's direct G label.

  [FLAG 3 — ODIR Hypertensive Retinopathy caveat]
  ODIR H label is assigned from patient medical records, not from fundus
  image findings. The mapping to Hypertensive Retinopathy is an imperfect
  but usable training signal. Document this in methodology.

  [FLAG 4 — APTOS grade 0 ≠ Normal]
  APTOS images are masked on all heads except dr_presence and dr_severity.
  This includes the Normal head — APTOS grade 0 does NOT mean no disease.
  Masked loss correctly handles this.
""")

if val_flags:
    print("  [AUROC RELIABILITY FLAGS — Val set positives < 30]")
    for head, count in val_flags:
        print(f"    ⚠  {head}: only {count} positives in val → AUROC unreliable")
        print(f"       Report with confidence interval and explicit sample size caveat.")
else:
    print("  [AUROC RELIABILITY] All heads have ≥ 30 val positives. ✓")

# ─────────────────────────────────────────────────────────────────────────────
# 9. pos_weight SUMMARY (copy-paste ready for training config)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 9 — pos_weight values (copy-paste for training config)")
print("=" * 70)
print("""
  These values go into torch.nn.BCEWithLogitsLoss(pos_weight=...) per head.
  Computed as: neg_count / pos_count on the TRAINING set only.
  Recompute if any preprocessing changes the dataset composition.
""")
print("  pos_weights = {")
for head, pw in pos_weights.items():
    print(f"    '{head}': {pw},")
print("  }")

# ─────────────────────────────────────────────────────────────────────────────
# 10. SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 10 — Saving outputs")
print("=" * 70)

# Save unified dataframe (all images, with split column)
unified.to_csv("/home/claude/unified_labels.csv", index=False)
print(f"  Saved: unified_labels.csv ({len(unified)} rows)")

# Save train/val separately
train_df.to_csv("/home/claude/train_labels.csv", index=False)
val_df.to_csv("/home/claude/val_labels.csv", index=False)
print(f"  Saved: train_labels.csv ({len(train_df)} rows)")
print(f"  Saved: val_labels.csv ({len(val_df)} rows)")

# Save pos_weights as a small reference file
import json
with open("/home/claude/pos_weights.json", "w") as f:
    json.dump(pos_weights, f, indent=2)
print(f"  Saved: pos_weights.json")

print("\n✓ Pipeline complete.")
