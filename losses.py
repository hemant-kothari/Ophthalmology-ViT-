"""
losses.py  —  RetinalLoss
Multi-Disease Retinal Screening System

Change log:
    v2  _coral_loss(): boundary aggregation changed from .sum(dim=1) to
        .mean(dim=1) before applying sample mask. This normalises the CORAL
        loss to the same scale as the binary BCE heads regardless of the number
        of boundaries (4), making the head weight of 1.0 consistent across heads.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Head ordering — must match dataset.py LABEL_COLS exactly
#   index 0: dr_presence
#   index 1: dr_severity
#   index 2: glaucoma
#   index 3: amd
#   index 4: hyp_retinopathy
#   index 5: normal

BINARY_HEAD_NAMES     = ["dr_presence", "glaucoma", "amd", "hyp_retinopathy", "normal"]
BINARY_HEAD_LABEL_IDX = [0, 2, 3, 4, 5]
BINARY_HEAD_MASK_IDX  = [0, 2, 3, 4, 5]
SEVERITY_LABEL_IDX    = 1
SEVERITY_MASK_IDX     = 1


def _coral_label_to_targets(grades: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """
    Convert ordinal grade labels to CORAL binary boundary targets.

    grades     : [B] long tensor, values in {0, 1, 2, 3, 4}
    Returns
    targets : [B, num_classes-1] float32
              targets[i, k] = 1.0  iff  grades[i] > k
    """
    num_boundaries = num_classes - 1
    thresholds = torch.arange(num_boundaries, device=grades.device).unsqueeze(0)
    return (grades.unsqueeze(1) > thresholds).float()


def coral_logits_to_grade(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert CORAL boundary logits to predicted grade.
    Grade = number of boundary probabilities > 0.5.

    logits : [B, 4]
    returns: [B] long
    """
    probs  = torch.sigmoid(logits)
    grades = (probs > 0.5).sum(dim=1).long()
    return grades


class RetinalLoss(nn.Module):
    """
    Masked multi-head loss for the retinal screening model.

    Parameters
    ----------
    pos_weights_path : str or Path
    head_weights : dict or None  — per-head loss multipliers (None = all 1.0)
    label_smoothing : float      — epsilon for binary BCE heads (default 0.1)
    """

    def __init__(
        self,
        pos_weights_path: str | Path,
        head_weights: Optional[Dict[str, float]] = None,
        label_smoothing: float = 0.1,
    ):
        super().__init__()

        with open(pos_weights_path) as f:
            pw_dict = json.load(f)

        for name in BINARY_HEAD_NAMES:
            if name not in pw_dict:
                raise KeyError(f"pos_weights.json missing key: '{name}'")
            self.register_buffer(
                f"pw_{name}",
                torch.tensor(pw_dict[name], dtype=torch.float32),
            )

        default_weights = {
            "dr_presence":     1.0,
            "dr_severity":     1.0,
            "glaucoma":        1.0,
            "amd":             1.0,
            "hyp_retinopathy": 1.0,
            "normal":          1.0,
        }
        if head_weights:
            default_weights.update(head_weights)
        self.head_weights = default_weights

        self.label_smoothing = label_smoothing

    def _binary_head_loss(
        self,
        logits:     torch.Tensor,
        labels:     torch.Tensor,
        masks:      torch.Tensor,
        pos_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Masked BCE with logits + label smoothing for one binary head."""
        logits  = logits.squeeze(1)
        targets = labels.float()

        if self.label_smoothing > 0.0:
            e = self.label_smoothing
            targets = targets * (1.0 - e) + (1.0 - targets) * (e / 2.0)

        per_sample = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction="none"
        )

        masked  = per_sample * masks
        n_valid = masks.sum().clamp(min=1.0)
        return masked.sum() / n_valid

    def _coral_loss(
        self,
        logits: torch.Tensor,
        grades: torch.Tensor,
        masks:  torch.Tensor,
    ) -> torch.Tensor:
        """
        CORAL ordinal regression loss — mean over 4 boundaries per sample.

        Change 3: boundary aggregation is .mean(dim=1) not .sum(dim=1).
        This keeps the per-sample CORAL loss on the same scale (~0–1) as
        the binary BCE losses, making the default head weight of 1.0
        consistent and meaningful across all heads.
        """
        n_valid = masks.sum().clamp(min=1.0)
        if n_valid < 0.5:
            return logits.sum() * 0.0

        targets = _coral_label_to_targets(grades.long())

        per_sample_boundary = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )                                          # [B, 4]

        # Change 3: mean (not sum) over 4 boundaries -> [B]
        per_sample = per_sample_boundary.mean(dim=1)

        masked = per_sample * masks
        return masked.sum() / n_valid

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        labels:      torch.Tensor,
        masks:       torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Parameters
        ----------
        predictions : dict from model.forward()
        labels      : [B, 6] float32
        masks       : [B, 6] float32

        Returns
        -------
        total_loss  : scalar tensor
        head_losses : dict {head_name: scalar tensor}
        """
        head_losses: Dict[str, torch.Tensor] = {}

        for head_name, lbl_idx, msk_idx in zip(
            BINARY_HEAD_NAMES, BINARY_HEAD_LABEL_IDX, BINARY_HEAD_MASK_IDX
        ):
            pw   = getattr(self, f"pw_{head_name}")
            loss = self._binary_head_loss(
                logits    =predictions[head_name],
                labels    =labels[:, lbl_idx],
                masks     =masks[:,  msk_idx],
                pos_weight=pw,
            )
            head_losses[head_name] = loss

        head_losses["dr_severity"] = self._coral_loss(
            logits=predictions["dr_severity"],
            grades=labels[:, SEVERITY_LABEL_IDX],
            masks =masks[:,  SEVERITY_MASK_IDX],
        )

        total = sum(
            self.head_weights[name] * loss
            for name, loss in head_losses.items()
        )

        return total, head_losses


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json, tempfile, os

    pw = {"dr_presence": 1.87, "glaucoma": 10.31,
          "amd": 18.91, "hyp_retinopathy": 45.92, "normal": 2.45}
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(pw, tmp); tmp.close()

    # Test with hyp_retinopathy downweighted (Change 4 default)
    loss_fn = RetinalLoss(tmp.name, head_weights={"hyp_retinopathy": 0.25})
    os.unlink(tmp.name)

    assert loss_fn.head_weights["hyp_retinopathy"] == 0.25, "hyp downweight not applied"

    B = 8
    preds = {
        "dr_presence":     torch.randn(B, 1),
        "dr_severity":     torch.randn(B, 4),
        "glaucoma":        torch.randn(B, 1),
        "amd":             torch.randn(B, 1),
        "hyp_retinopathy": torch.randn(B, 1),
        "normal":          torch.randn(B, 1),
    }
    labels = torch.zeros(B, 6)
    labels[:2, 0] = 1.0
    labels[:2, 1] = 2.0
    labels[2:5, 0] = 1.0
    labels[2:5, 2] = 1.0

    masks = torch.ones(B, 6)
    masks[:2, 2:] = 0.0
    masks[:2, 1]  = 1.0
    masks[2:, 1]  = 0.0

    total, per_head = loss_fn(preds, labels, masks)
    print("Total loss:", total.item())
    for k, v in per_head.items():
        print(f"  {k:20s}: {v.item():.4f}")

    # Verify Change 3: CORAL loss bounded similarly to BCE (~0-1 range per sample)
    coral_val = per_head["dr_severity"].item()
    print(f"\nCORAL loss value: {coral_val:.4f}  (expect ~0-1 range after mean fix)")

    # CORAL grade inference
    logits = torch.tensor([[2.0, 1.5, -0.5, -1.0],
                            [2.0, 2.0,  2.0,  2.0]])
    grades = coral_logits_to_grade(logits)
    print(f"\ncoral_logits_to_grade: {grades.tolist()}  (expect [2, 4])")
    assert grades.tolist() == [2, 4]
    print("losses.py smoke-test passed")
