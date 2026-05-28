"""
train.py  --  Two-Stage Training Script
Multi-Disease Retinal Screening System

Change log v2:
    Change 2: Stage 2 LRs: last_blocks_lr=2e-5, heads_lr=2e-4
    Change 4: hyp_retinopathy downweighted 0.25 by default; CLI overrides merge
    Change 5: Stage 2 model selection uses composite score:
                  score = mean_auroc_excl_hyp + 0.25 * qwk
              where mean_auroc_excl_hyp = nanmean over [dr_presence, glaucoma,
              amd, normal] only (hyp excluded). Checkpoint/early-stop use score.
    Change 6: unfreeze_last_n_blocks(n=8)  (was n=6)
    Change 7: evaluate() accepts optional source_map; computes per-source AUROC

Usage:
    cd capstone_cv/src
    python train.py --stage 2 --csv ../dataset/unified_labels_preprocessed.csv --data_root ../dataset
"""

import argparse
import json
import math
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from sklearn.metrics import roc_auc_score, cohen_kappa_score

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))

from dataset import RetinalDataset, build_dataloaders
from losses  import RetinalLoss, coral_logits_to_grade
from model   import RetinalScreeningModel

_CAPSTONE_ROOT   = _SRC.parent
_DATA_ROOT       = _CAPSTONE_ROOT / "data"
_CSV_PATH        = _DATA_ROOT / "unified_labels_preprocessed.csv"
_POS_WEIGHTS     = _SRC / "pos_weights.json"
_CHECKPOINTS_DIR = _SRC / "checkpoints"

BINARY_HEAD_NAMES = ["dr_presence", "glaucoma", "amd", "hyp_retinopathy", "normal"]

# Heads used in composite score (Change 5: hyp excluded)
SCORE_AUROC_HEADS = ["dr_presence", "glaucoma", "amd", "normal"]


# ─────────────────────────────────────────────────────────────────────────────
# LR Scheduler: linear warmup -> cosine decay
# ─────────────────────────────────────────────────────────────────────────────
def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation  (Change 7: optional per-source AUROC)
# ─────────────────────────────────────────────────────────────────────────────
HEAD_LABEL_IDX = {
    "dr_presence": 0, "dr_severity": 1,
    "glaucoma": 2, "amd": 3, "hyp_retinopathy": 4, "normal": 5,
}


@torch.no_grad()
def evaluate(
    model:      nn.Module,
    loader:     DataLoader,
    loss_fn:    RetinalLoss,
    device:     torch.device,
    source_map:         Optional[Dict[str, str]] = None,
    compute_per_source: bool = True,
) -> Tuple[float, Dict[str, float], float, Dict[str, Dict[str, float]]]:
    """
    Run full validation pass.

    Parameters
    ----------
    source_map         : dict {image_id -> source} or None.
    compute_per_source : bool (default True).
        When False, skip per-source accumulation entirely and return an
        empty dict for auroc_per_source.  The full per-head AUROC, QWK,
        and val_loss are always computed regardless of this flag.

    Returns
    -------
    avg_loss        : float
    auroc_per_head  : dict {head -> AUROC}
    qwk             : float  (DR severity quadratic weighted kappa)
    auroc_per_source: nested dict {source -> {head -> AUROC}}
                      Empty dict when source_map is None or compute_per_source=False.
    """
    model.eval()

    total_loss = 0.0
    n_batches  = 0

    binary_preds  = {h: [] for h in BINARY_HEAD_NAMES}
    binary_labels = {h: [] for h in BINARY_HEAD_NAMES}
    # Change 7: per-source accumulators
    src_preds  = {h: {} for h in BINARY_HEAD_NAMES}  # {head: {source: [probs]}}
    src_labels = {h: {} for h in BINARY_HEAD_NAMES}  # {head: {source: [labels]}}

    sev_pred_grades = []
    sev_true_grades = []

    for batch in loader:
        images    = batch["image"].to(device, non_blocking=True)
        labels    = batch["labels"].to(device, non_blocking=True)
        masks     = batch["masks"].to(device, non_blocking=True)
        image_ids = batch["image_id"]   # list of strings

        preds = model(images)
        loss, _ = loss_fn(preds, labels, masks)
        total_loss += loss.item()
        n_batches  += 1

        for head_name in BINARY_HEAD_NAMES:
            lbl_idx = HEAD_LABEL_IDX[head_name]
            m = masks[:, lbl_idx].bool()
            if m.sum() == 0:
                continue
            probs = torch.sigmoid(preds[head_name]).squeeze(1)
            binary_preds[head_name].append(probs[m].cpu())
            binary_labels[head_name].append(labels[m, lbl_idx].cpu())

            # Accumulate per-source (only when requested)
            if source_map is not None and compute_per_source:
                valid_ids = [image_ids[i] for i in range(len(image_ids)) if m[i].item()]
                valid_probs  = probs[m].cpu().tolist()
                valid_labels = labels[m, lbl_idx].cpu().tolist()
                for iid, p, l in zip(valid_ids, valid_probs, valid_labels):
                    src = source_map.get(iid, "unknown")
                    if src not in src_preds[head_name]:
                        src_preds[head_name][src]  = []
                        src_labels[head_name][src] = []
                    src_preds[head_name][src].append(p)
                    src_labels[head_name][src].append(l)

        sev_mask = masks[:, 1].bool()
        if sev_mask.sum() > 0:
            pred_grades = coral_logits_to_grade(preds["dr_severity"])
            sev_pred_grades.append(pred_grades[sev_mask].cpu())
            sev_true_grades.append(labels[sev_mask, 1].long().cpu())

    avg_loss = total_loss / max(n_batches, 1)

    # Global AUROC per head
    auroc_per_head: Dict[str, float] = {}
    for head_name in BINARY_HEAD_NAMES:
        if not binary_preds[head_name]:
            auroc_per_head[head_name] = float("nan")
            continue
        all_probs  = torch.cat(binary_preds[head_name]).numpy()
        all_labels = torch.cat(binary_labels[head_name]).numpy().astype(int)
        if len(np.unique(all_labels)) < 2:
            auroc_per_head[head_name] = float("nan")
        else:
            try:
                auroc_per_head[head_name] = float(roc_auc_score(all_labels, all_probs))
            except Exception:
                auroc_per_head[head_name] = float("nan")

    # QWK
    if sev_pred_grades:
        try:
            qwk = float(cohen_kappa_score(
                torch.cat(sev_true_grades).numpy(),
                torch.cat(sev_pred_grades).numpy(),
                weights="quadratic",
            ))
        except Exception:
            qwk = float("nan")
    else:
        qwk = float("nan")

    # Per-source AUROC (skipped when compute_per_source=False)
    auroc_per_source: Dict[str, Dict[str, float]] = {}
    if source_map is not None and compute_per_source:
        all_sources = set()
        for head_name in BINARY_HEAD_NAMES:
            all_sources.update(src_preds[head_name].keys())

        for src in sorted(all_sources):
            auroc_per_source[src] = {}
            for head_name in BINARY_HEAD_NAMES:
                p_list = src_preds[head_name].get(src, [])
                l_list = src_labels[head_name].get(src, [])
                if len(p_list) < 2 or len(np.unique(l_list)) < 2:
                    auroc_per_source[src][head_name] = float("nan")
                else:
                    try:
                        auroc_per_source[src][head_name] = float(
                            roc_auc_score(
                                np.array(l_list, dtype=int),
                                np.array(p_list),
                            )
                        )
                    except Exception:
                        auroc_per_source[src][head_name] = float("nan")

    return avg_loss, auroc_per_head, qwk, auroc_per_source


# ─────────────────────────────────────────────────────────────────────────────
# Epoch summary printer
# ─────────────────────────────────────────────────────────────────────────────
def _print_epoch_summary(
    epoch: int, total_epochs: int,
    train_loss: float, val_loss: float,
    auroc: Dict[str, float], qwk: float,
    lr: float, elapsed: float,
    score: float,
    mean_auroc_excl_hyp: float,
):
    mean_auroc = float(np.nanmean(list(auroc.values())))
    drp  = auroc.get("dr_presence",     float("nan"))
    glau = auroc.get("glaucoma",        float("nan"))
    amd  = auroc.get("amd",             float("nan"))
    hyp  = auroc.get("hyp_retinopathy", float("nan"))
    norm = auroc.get("normal",          float("nan"))
    print(
        f"  Ep {epoch+1:>2}/{total_epochs} | "
        f"TrLoss {train_loss:.4f} | VlLoss {val_loss:.4f} | "
        f"mAUROC {mean_auroc:.4f} | mAUROC-4h {mean_auroc_excl_hyp:.4f} | "
        f"DRP {drp:.3f} Gla {glau:.3f} AMD {amd:.3f} "
        f"Hyp {hyp:.3f} Nor {norm:.3f} | "
        f"QWK {qwk:.3f} | Score {score:.4f} | "
        f"LR {lr:.2e} | {elapsed:.0f}s"
    )


def _print_per_source_auroc(
    auroc_per_source: Dict[str, Dict[str, float]]
):
    """Compact per-source AUROC line printed after epoch summary."""
    if not auroc_per_source:
        return
    parts = []
    for src in sorted(auroc_per_source):
        h = auroc_per_source[src]
        vals = [f"{h.get(n, float('nan')):.3f}" for n in BINARY_HEAD_NAMES]
        parts.append(f"{src:5s}:[{' '.join(vals)}]")
    head_abbr = "DRP  Gla  AMD  Hyp  Nor"
    print(f"    per-src ({head_abbr}): {' | '.join(parts)}")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1
# ─────────────────────────────────────────────────────────────────────────────
def train_stage1(
    model:          RetinalScreeningModel,
    train_loader:   DataLoader,
    val_loader:     DataLoader,
    loss_fn:        RetinalLoss,
    device:         torch.device,
    checkpoint_dir: Path,
    max_epochs:     int = 15,
    patience:       int = 5,
) -> float:
    print("\n" + "=" * 72)
    print("  STAGE 1  --  Backbone frozen, training projection + heads only")
    print("=" * 72)

    model.freeze_backbone()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-6
    )

    best_val_loss = float("inf")
    epochs_no_imp = 0
    best_ckpt     = checkpoint_dir / "best_stage1.pth"

    epoch_bar = tqdm(range(max_epochs), desc="Stage 1", unit="ep", leave=True)

    for epoch in epoch_bar:
        t0 = time.time()
        model.train()
        train_loss_accum = 0.0

        batch_bar = tqdm(train_loader, desc=f"  S1 Ep{epoch+1:02d}",
                         leave=False, unit="batch", dynamic_ncols=True)
        for batch in batch_bar:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            masks  = batch["masks"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds = model(images)
            loss, _ = loss_fn(preds, labels, masks)
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item()
            batch_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss = train_loss_accum / len(train_loader)
        scheduler.step()

        val_loss, auroc, qwk, _ = evaluate(model, val_loader, loss_fn, device)
        mean_auroc_excl_hyp = float(np.nanmean([auroc.get(h, float("nan")) for h in SCORE_AUROC_HEADS]))
        score = mean_auroc_excl_hyp + 0.25 * qwk
        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        _print_epoch_summary(epoch, max_epochs, train_loss, val_loss,
                             auroc, qwk, lr_now, elapsed, score, mean_auroc_excl_hyp)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss  = val_loss
            epochs_no_imp  = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_loss": best_val_loss}, best_ckpt)
            epoch_bar.set_postfix({"best_vloss": f"{best_val_loss:.4f}", "lr": f"{lr_now:.2e}"})
        else:
            epochs_no_imp += 1
            epoch_bar.set_postfix({"best_vloss": f"{best_val_loss:.4f}",
                                   "no_imp": epochs_no_imp, "lr": f"{lr_now:.2e}"})
            if epochs_no_imp >= patience:
                print(f"\n  Early stopping at epoch {epoch+1}.")
                break

    print(f"\n  Stage 1 complete. Best val loss: {best_val_loss:.4f}")
    print(f"  Checkpoint: {best_ckpt}")
    return best_val_loss


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2
# ─────────────────────────────────────────────────────────────────────────────
def train_stage2(
    model:          RetinalScreeningModel,
    train_loader:   DataLoader,
    val_loader:     DataLoader,
    loss_fn:        RetinalLoss,
    device:         torch.device,
    checkpoint_dir: Path,
    csv_path:       str,
    stage1_ckpt:    Optional[Path] = None,
    max_epochs:     int = 30,
    patience:       int = 5,
    warmup_epochs:  int = 3,
    grad_clip_norm: float = 1.0,
    accum_steps:    int = 4,
) -> float:
    """
    Stage 2: partial fine-tuning, LLRD, composite score model selection.

    Changes vs v1:
        Change 2: LRs raised to 2e-5 / 2e-4
        Change 5: model selection uses  score = mean_auroc_excl_hyp + 0.25*qwk
        Change 6: n=8 blocks unfrozen (was 6)
        Change 7: per-source AUROC printed each epoch
    """
    print("\n" + "=" * 72)
    print("  STAGE 2  --  Partial fine-tuning, LLRD, grad accumulation")
    print(f"  Mini-batch: {train_loader.batch_size}  x  accum_steps: {accum_steps}"
          f"  =  effective batch: {train_loader.batch_size * accum_steps}")
    print("=" * 72)

    # Change 7: build source_map from CSV  (image_id -> source)
    df_full = pd.read_csv(csv_path)
    source_map = pd.Series(df_full.source.values, index=df_full.image_id).to_dict()
    print(f"  Source map loaded: {len(source_map):,} entries")

    # Load Stage 1 checkpoint
    s1_path = stage1_ckpt or (checkpoint_dir / "best_stage1.pth")
    if s1_path.exists():
        ckpt = torch.load(s1_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded Stage 1 checkpoint (epoch {ckpt['epoch']+1}, "
              f"val_loss={ckpt['val_loss']:.4f})")
    else:
        print(f"  WARNING: Stage 1 checkpoint not found at {s1_path}.")

    # Change 6: unfreeze 8 blocks (was 6)
    model.unfreeze_last_n_blocks(n=8)

    # Change 2: LRs raised; pass llrd_factor=0.75 (Change 1 via model.py)
    param_groups = model.get_parameter_groups(
        last_blocks_lr=2e-5,   # Change 2: was 1e-5
        heads_lr=2e-4,         # Change 2: was 1e-4
        weight_decay=0.05,
        llrd_factor=0.75,      # Change 1: LLRD
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = _make_warmup_cosine_scheduler(optimizer, warmup_epochs, max_epochs)

    best_score      = -1.0
    epochs_no_imp   = 0
    best_ckpt_path  = checkpoint_dir / "best_stage2.pth"

    epoch_bar = tqdm(range(max_epochs), desc="Stage 2", unit="ep", leave=True)

    for epoch in epoch_bar:
        t0 = time.time()

        # Train with gradient accumulation
        model.train()
        train_loss_accum = 0.0
        optimizer.zero_grad(set_to_none=True)

        batch_bar = tqdm(train_loader, desc=f"  S2 Ep{epoch+1:02d}",
                         leave=False, unit="batch", dynamic_ncols=True)
        for step, batch in enumerate(batch_bar):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            masks  = batch["masks"].to(device, non_blocking=True)

            preds = model(images)
            loss, _ = loss_fn(preds, labels, masks)
            scaled_loss = loss / accum_steps
            scaled_loss.backward()

            train_loss_accum += loss.item()
            batch_bar.set_postfix({"loss": f"{loss.item():.4f}"})

            is_accum_step = ((step + 1) % accum_steps == 0)
            is_last_batch = ((step + 1) == len(train_loader))
            if is_accum_step or is_last_batch:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = train_loss_accum / len(train_loader)
        scheduler.step()

        # ── Validate (always full eval; per-source only when needed) ──
        # Compute score with a lightweight evaluate first, then re-run with
        # per-source accumulation on qualifying epochs to avoid the overhead
        # every epoch.  Actually: we run evaluate once with compute_per_source
        # gated by do_per_source, but we need score before we can set is_best.
        # Solution: compute score from a plain evaluate, then is_best determines
        # do_per_source, and we re-use that same evaluate result.
        #
        # Implementation: evaluate runs once; is_best is derived from score
        # computed immediately after; do_per_source controls whether we called
        # evaluate with per-source accumulation or not.
        #
        # We resolve this cleanly with two passes only when strictly necessary:
        #   - Most epochs: evaluate without per-source (fast)
        #   - Qualifying epochs (every 5 / last / new best): evaluate with per-source
        #
        # Since "new best" depends on score which depends on evaluate, we use a
        # two-step approach: run cheap evaluate first, determine is_best, then
        # if is_best AND we didn't already do per-source, run again with it.

        is_periodic  = (epoch % 5 == 0) or (epoch == max_epochs - 1)

        # Step 1: always run full eval (per-source only on periodic epochs)
        val_loss, auroc, qwk, auroc_per_source = evaluate(
            model, val_loader, loss_fn, device,
            source_map=source_map,
            compute_per_source=is_periodic,
        )

        # Composite score (Change 5)
        mean_auroc_excl_hyp = float(np.nanmean(
            [auroc.get(h, float("nan")) for h in SCORE_AUROC_HEADS]
        ))
        score   = mean_auroc_excl_hyp + 0.25 * (qwk if not np.isnan(qwk) else 0.0)
        is_best = score > best_score + 1e-5

        # Step 2: if new best but we skipped per-source above, run again with it
        if is_best and not is_periodic:
            _, _, _, auroc_per_source = evaluate(
                model, val_loader, loss_fn, device,
                source_map=source_map,
                compute_per_source=True,
            )

        do_per_source = is_periodic or is_best

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        _print_epoch_summary(epoch, max_epochs, train_loss, val_loss,
                             auroc, qwk, lr_now, elapsed, score, mean_auroc_excl_hyp)
        if do_per_source and auroc_per_source:
            _print_per_source_auroc(auroc_per_source)

        # Early stopping + checkpoint (Change 5: on composite score)
        if is_best:
            best_score     = score
            epochs_no_imp  = 0
            torch.save(
                {
                    "epoch":               epoch,
                    "model_state":         model.state_dict(),
                    "optimizer_state":     optimizer.state_dict(),
                    "score":               best_score,
                    "mean_auroc_excl_hyp": mean_auroc_excl_hyp,
                    "auroc_per_head":      auroc,
                    "qwk":                 qwk,
                    "auroc_per_source":    auroc_per_source,
                },
                best_ckpt_path,
            )
            epoch_bar.set_postfix({"best_score": f"{best_score:.4f}",
                                   "lr_bb": f"{lr_now:.2e}"})
        else:
            epochs_no_imp += 1
            epoch_bar.set_postfix({"best_score": f"{best_score:.4f}",
                                   "no_imp": epochs_no_imp,
                                   "lr_bb": f"{lr_now:.2e}"})
            if epochs_no_imp >= patience:
                print(f"\n  Early stopping at epoch {epoch+1} (patience {patience}).")
                break

    print(f"\n  Stage 2 complete. Best score: {best_score:.4f}")
    print(f"  Checkpoint: {best_ckpt_path}")
    return best_score


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Retinal Screening -- Two-Stage Training")
    parser.add_argument("--csv",       default=str(_CSV_PATH))
    parser.add_argument("--data_root", default=str(_DATA_ROOT))
    parser.add_argument("--pw",        default=str(_POS_WEIGHTS))
    parser.add_argument("--ckpt_dir",  default=str(_CHECKPOINTS_DIR))
    parser.add_argument("--stage",     default="both", choices=["1","2","both"])
    parser.add_argument("--batch_size",    type=int,   default=32)
    parser.add_argument("--num_workers",   type=int,   default=4)
    parser.add_argument("--proj_dim",      type=int,   default=512)
    parser.add_argument("--dropout",       type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--head_weights",  default=None,
                        help='e.g. "dr_severity=1.5"  (hyp_retinopathy=0.25 is always default)')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory // 1024**3} GB)")
    else:
        print("  WARNING: CUDA not available -- training on CPU (very slow)")
    print(f"  Device: {device}")

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n  Building DataLoaders...")
    train_loader, val_loader = build_dataloaders(
        csv_path   =args.csv,
        data_root  =args.data_root,
        batch_size =args.batch_size,
        num_workers=args.num_workers,
        pin_memory =(device.type == "cuda"),
    )
    print(f"  Train: {len(train_loader.dataset):,} ({len(train_loader)} batches)")
    print(f"  Val:   {len(val_loader.dataset):,} ({len(val_loader)} batches)")

    print("\n  Loading model...")
    model = RetinalScreeningModel(proj_dim=args.proj_dim, dropout=args.dropout).to(device)

    # Change 4: hyp_retinopathy=0.25 is the default; CLI overrides merge on top
    hw = {"hyp_retinopathy": 0.25}
    if args.head_weights:
        for item in args.head_weights.split(","):
            k, v = item.strip().split("=")
            hw[k.strip()] = float(v.strip())   # CLI takes priority
    print(f"  Head weights: {hw}")

    loss_fn = RetinalLoss(
        pos_weights_path=args.pw,
        head_weights=hw,
        label_smoothing=args.label_smoothing,
    ).to(device)

    run_s1 = args.stage in ("1", "both")
    run_s2 = args.stage in ("2", "both")

    S2_BATCH_SIZE  = 8
    S2_ACCUM_STEPS = 4

    if run_s1:
        train_stage1(model, train_loader, val_loader, loss_fn, device, ckpt_dir)

    if run_s2:
        print(f"\n  Rebuilding train DataLoader for Stage 2: "
              f"batch_size={S2_BATCH_SIZE} x {S2_ACCUM_STEPS} = effective {S2_BATCH_SIZE*S2_ACCUM_STEPS}")
        s2_train_loader = torch.utils.data.DataLoader(
            RetinalDataset(args.csv, args.data_root, split="train"),
            batch_size=S2_BATCH_SIZE,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            persistent_workers=(args.num_workers > 0),
        )
        train_stage2(
            model, s2_train_loader, val_loader, loss_fn, device, ckpt_dir,
            csv_path=args.csv,
            accum_steps=S2_ACCUM_STEPS,
        )

    print("\n  Training complete.")


if __name__ == "__main__":
    main()
