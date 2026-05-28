"""
model.py  —  RetinalScreeningModel
Multi-Disease Retinal Screening System

Architecture (per project plan Section 3):
    Backbone   : RETFound ViT-Large  (1024-dim CLS token)
    Projection : Linear(1024->512) + LayerNorm + GELU  (shared across all heads)
    Heads      : 5 x binary Linear(512->1)             (raw BCE logits)
                 1 x CORAL  Linear(512->256)+GELU+Linear(256->4)  (4 boundary logits)

Change log:
    v3  get_parameter_groups() now applies layer-wise LR decay (LLRD).
        Each unfrozen ViT block gets its own param group with LR decayed by
        llrd_factor per step away from the last block (default 0.75).

File layout expected:
    capstone_cv/
    model+weights/
      RETFound_model/        <- models_vit.py lives here
      RETFound_weights/
        RETFound_mae_natureCFP.pth
    src/
      model.py              <- this file
"""

import sys
import warnings
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

_SRC_DIR        = Path(__file__).resolve().parent
_RETFOUND_MODEL = _SRC_DIR.parent / "model+weights" / "RETFound_model"
_RETFOUND_WEIGHTS = (
    _SRC_DIR.parent / "model+weights" / "RETFound_weights"
    / "RETFound_mae_natureCFP.pth"
)

if str(_RETFOUND_MODEL) not in sys.path:
    sys.path.insert(0, str(_RETFOUND_MODEL))

try:
    import models_vit
except ImportError as e:
    raise ImportError(
        f"Cannot import models_vit from {_RETFOUND_MODEL}.\n"
        f"Make sure the RETFound_model folder is at: {_RETFOUND_MODEL}\n"
        f"Original error: {e}"
    )


HEAD_NAMES = ["dr_presence", "dr_severity", "glaucoma", "amd", "hyp_retinopathy", "normal"]


class RetinalScreeningModel(nn.Module):
    """
    Multi-disease retinal screening model.

    Parameters
    ----------
    weights_path : str or Path or None
    proj_dim : int   (512 default; reduce to 256 if overfitting)
    dropout  : float (0.1 default)
    """

    BACKBONE_EMBED_DIM = 1024

    def __init__(
        self,
        weights_path=None,
        proj_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.backbone = models_vit.RETFound_mae(
            img_size=224,
            num_classes=0,
            global_pool=False,
            drop_rate=0.0,
        )

        wp = Path(weights_path) if weights_path else _RETFOUND_WEIGHTS
        if not wp.exists():
            raise FileNotFoundError(
                f"RETFound weights not found at: {wp}\n"
                f"Download RETFound_mae_natureCFP.pth and place it at that path."
            )
        checkpoint = torch.load(wp, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)

        # Gradient checkpointing: recompute activations during backward.
        # Reduces GPU memory ~60% at cost of ~20% slower training.
        # Essential for ViT-Large partial fine-tuning on a 7 GB GPU.
        self.backbone.set_grad_checkpointing(enable=True)

        missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
        loaded = len(state_dict) - len(missing)
        print(
            f"[RetinalScreeningModel] Loaded {loaded}/{len(state_dict)} backbone layers "
            f"(strict=False).  Missing: {len(missing)}, Unexpected: {len(unexpected)}"
        )
        if missing:
            other_keys = [k for k in missing if "head" not in k]
            if other_keys:
                warnings.warn(f"Non-head keys missing from backbone load: {other_keys[:5]}")

        self.proj_dim = proj_dim
        self.shared_projection = nn.Sequential(
            nn.Linear(self.BACKBONE_EMBED_DIM, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        self.drop = nn.Dropout(p=dropout)

        self.head_dr_presence     = nn.Linear(proj_dim, 1)
        self.head_glaucoma        = nn.Linear(proj_dim, 1)
        self.head_amd             = nn.Linear(proj_dim, 1)
        self.head_hyp_retinopathy = nn.Linear(proj_dim, 1)
        self.head_normal          = nn.Linear(proj_dim, 1)

        self.head_dr_severity = nn.Sequential(
            nn.Linear(proj_dim, 256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 4),
        )

        self._init_new_layers()

    def _init_new_layers(self):
        for module in [self.shared_projection, self.head_dr_severity]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        for head in [
            self.head_dr_presence, self.head_glaucoma, self.head_amd,
            self.head_hyp_retinopathy, self.head_normal,
        ]:
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)

    # ── Freeze / unfreeze ─────────────────────────────────────────────────
    def freeze_backbone(self):
        """Stage 1: freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(
            f"[freeze_backbone] Backbone frozen. "
            f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.1f}%)"
        )

    def unfreeze_last_n_blocks(self, n: int = 8):
        """
        Stage 2 partial fine-tuning: unfreeze only the last n transformer
        blocks and the final backbone LayerNorm. Everything else stays frozen.

        ViT-Large has 24 blocks (indices 0-23).
        n=8 unfreezes blocks 16-23.

        Why n=8 (not full unfreeze):
        - Full 303M unfreeze OOMs on 7 GB even with gradient checkpointing.
        - Early blocks encode low-level structure already learned from 1.6M
          pretraining images — little benefit updating them on 13K images.
        - Gradient checkpointing keeps activation memory constant regardless of
          n; only optimizer state grows (~12.5M params per block x 8 = ~100M).
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

        total_blocks = len(self.backbone.blocks)
        for block in self.backbone.blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

        for param in self.backbone.norm.parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        unfrozen_block_params = sum(
            p.numel() for b in self.backbone.blocks[-n:] for p in b.parameters()
        )
        print(
            f"[unfreeze_last_n_blocks] Unfroze last {n}/{total_blocks} blocks + backbone.norm.\n"
            f"  Backbone blocks unfrozen: {unfrozen_block_params:,} params\n"
            f"  Total trainable:          {trainable:,} / {total:,} ({100*trainable/total:.1f}%)"
        )

    # ── LLRD parameter groups (Change 1) ──────────────────────────────────
    def get_parameter_groups(
        self,
        last_blocks_lr: float,
        heads_lr: float,
        weight_decay: float = 0.05,
        llrd_factor: float = 0.75,
    ) -> list:
        """
        AdamW parameter groups with layer-wise LR decay (LLRD).

        Each unfrozen ViT block gets its own param group. LR decays by
        llrd_factor for each step away from the last block:

            rank i from end (0 = last block):
                lr = last_blocks_lr * (llrd_factor ** i)

        Example with last_blocks_lr=2e-5, llrd_factor=0.75, n=8:
            block 23 (last)  : 2.00e-5
            block 22         : 1.50e-5
            block 21         : 1.13e-5
            block 20         : 8.44e-6
            block 19         : 6.33e-6
            block 18         : 4.75e-6
            block 17         : 3.56e-6
            block 16 (first) : 2.67e-6

        backbone.norm    : last_blocks_lr (same as last block)
        projection+heads : heads_lr (highest LR, 2e-4)

        Frozen early blocks are NOT in any optimizer group — zero overhead.
        """
        # Find unfrozen block indices in ascending order (first -> last)
        unfrozen_indices = [
            idx for idx, block in enumerate(self.backbone.blocks)
            if any(p.requires_grad for p in block.parameters())
        ]

        param_groups = []

        # Blocks: rank 0 = last (highest LR), rank n-1 = first (lowest LR)
        for rank, block_idx in enumerate(reversed(unfrozen_indices)):
            block_lr = last_blocks_lr * (llrd_factor ** rank)
            param_groups.append({
                "params":       list(self.backbone.blocks[block_idx].parameters()),
                "lr":           block_lr,
                "weight_decay": weight_decay,
                "name":         f"backbone_block_{block_idx}",
            })

        # backbone.norm: same LR as last block
        norm_params = [p for p in self.backbone.norm.parameters() if p.requires_grad]
        if norm_params:
            param_groups.append({
                "params":       norm_params,
                "lr":           last_blocks_lr,
                "weight_decay": weight_decay,
                "name":         "backbone_norm",
            })

        # Projection + all task heads
        heads_params = (
            list(self.shared_projection.parameters())
            + list(self.head_dr_presence.parameters())
            + list(self.head_glaucoma.parameters())
            + list(self.head_amd.parameters())
            + list(self.head_hyp_retinopathy.parameters())
            + list(self.head_normal.parameters())
            + list(self.head_dr_severity.parameters())
        )
        param_groups.append({
            "params":       heads_params,
            "lr":           heads_lr,
            "weight_decay": weight_decay,
            "name":         "projection_and_heads",
        })

        # Log the LR schedule
        print(f"[get_parameter_groups] LLRD factor={llrd_factor}, "
              f"{len(unfrozen_indices)} unfrozen blocks + norm + heads:")
        for g in param_groups:
            n_p = sum(p.numel() for p in g["params"])
            print(f"  {g['name']:35s}  lr={g['lr']:.2e}  params={n_p:,}")

        return param_groups

    # ── Forward ────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x : [B, 3, 224, 224] ImageNet-normalised fundus images.

        Returns dict of raw logits (no sigmoid):
            dr_presence     : [B, 1]
            dr_severity     : [B, 4]  (4 CORAL boundary logits)
            glaucoma        : [B, 1]
            amd             : [B, 1]
            hyp_retinopathy : [B, 1]
            normal          : [B, 1]
        """
        features = self.backbone.forward_features(x)
        shared   = self.shared_projection(features)
        shared   = self.drop(shared)

        return {
            "dr_presence":     self.head_dr_presence(shared),
            "dr_severity":     self.head_dr_severity(shared),
            "glaucoma":        self.head_glaucoma(shared),
            "amd":             self.head_amd(shared),
            "hyp_retinopathy": self.head_hyp_retinopathy(shared),
            "normal":          self.head_normal(shared),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Building model...")
    model = RetinalScreeningModel()
    model.eval()

    dummy = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(dummy)

    print("\nForward pass output shapes:")
    for k, v in out.items():
        print(f"  {k:20s}: {tuple(v.shape)}")

    print("\nParameter counts:")
    total     = sum(p.numel() for p in model.parameters())
    backbone  = sum(p.numel() for p in model.backbone.parameters())
    proj_head = total - backbone
    print(f"  Backbone:          {backbone:>12,}")
    print(f"  Projection+Heads:  {proj_head:>12,}")
    print(f"  Total:             {total:>12,}")

    print("\nFreeze / partial-unfreeze + LLRD test:")
    model.freeze_backbone()
    model.unfreeze_last_n_blocks(n=8)
    groups = model.get_parameter_groups(
        last_blocks_lr=2e-5, heads_lr=2e-4, llrd_factor=0.75
    )
    block_groups = [g for g in groups if g["name"].startswith("backbone_block_")]
    if len(block_groups) > 1:
        lrs = [g["lr"] for g in block_groups]
        assert lrs[0] >= lrs[-1], f"LRs should decay last->first: {lrs}"
        print(f"  Block LRs (last->first): {[f'{lr:.2e}' for lr in lrs]}")
    print("model.py smoke-test passed")
