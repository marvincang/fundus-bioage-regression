"""RETFound ViT-Large backbone with controlled continuous vs. CORAL ordinal heads."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import timm
import torch
import torch.nn as nn


class CoralLayer(nn.Module):
    """Consistent Rank Logits (CORAL) layer: shared weight vector + (K-1) independent biases.

    Reference: Cao, Mirjalili, & Raschka (2020), Pattern Recognition Letters.
    """

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, 1, bias=False)
        # Initialize biases smoothly decreasing so initial cumulative probs are ordered
        init_biases = torch.linspace(2.0, -2.0, steps=num_classes - 1)
        self.bias = nn.Parameter(init_biases)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_features) -> logits: (B, num_classes - 1)
        return self.fc(x) + self.bias


class RETFoundAgeModel(nn.Module):
    """RETFound ViT-Large with shared projection neck and swapped final head.

    Architectural controls:
      - Backbone: vit_large_patch16_224 (global_pool='avg'), loaded from RETFound MAE checkpoint.
      - Partial freeze: patch_embed, cls_token, pos_embed, blocks.0..(unfreeze_from-1) frozen;
        blocks.(unfreeze_from)..23 and fc_norm unfrozen.
      - Shared neck: LayerNorm(1024) -> Linear(1024, 256) -> GELU -> Dropout(dropout).
      - Final layer (ONLY difference between arms):
          * head_type == 'regression':      nn.Linear(256, 1)
          * head_type == 'heteroscedastic': nn.Linear(256, 2) -> [mu, log_var]
          * head_type == 'coral':           CoralLayer(256, num_classes)
    """

    def __init__(
        self,
        weights_path: Optional[str | Path],
        head_type: str = "regression",
        num_classes: int = 24,
        proj_dim: int = 256,
        dropout: float = 0.2,
        unfreeze_from_block: int = 16,
        model_name: str = "vit_large_patch16_224",
        drop_path_rate: float = 0.2
    ) -> None:
        super().__init__()
        if head_type not in {"regression", "coral", "heteroscedastic"}:
            raise ValueError(f"Unsupported head_type: {head_type}")

        self.head_type = head_type
        self.num_classes = num_classes
        self.unfreeze_from_block = unfreeze_from_block

        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            global_pool="avg",
            drop_path_rate=drop_path_rate
        )
        if weights_path is not None:
            self._load_retfound_weights(Path(weights_path))

        self._apply_partial_freeze(unfreeze_from_block)

        embed_dim = self.backbone.num_features  # 1024 for ViT-Large
        self.neck = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if head_type == "regression":
            self.head: nn.Module = nn.Linear(proj_dim, 1)
            nn.init.zeros_(self.head.bias)
        elif head_type == "heteroscedastic":
            self.head = nn.Linear(proj_dim, 2)
            nn.init.zeros_(self.head.bias)
        else:
            self.head = CoralLayer(proj_dim, num_classes=num_classes)

    def _load_retfound_weights(self, weights_path: Path) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(f"RETFound weights not found at: {weights_path}")

        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        # Strip MAE decoder parameters and map pretrained norm -> fc_norm for global_pool='avg'
        enc_sd: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith("decoder") or k == "mask_token":
                continue
            if k == "norm.weight" and hasattr(self.backbone, "fc_norm"):
                enc_sd["fc_norm.weight"] = v
            elif k == "norm.bias" and hasattr(self.backbone, "fc_norm"):
                enc_sd["fc_norm.bias"] = v
            else:
                enc_sd[k] = v

        msg = self.backbone.load_state_dict(enc_sd, strict=False)
        if msg.missing_keys or msg.unexpected_keys:
            raise RuntimeError(
                f"RETFound weight load mismatch! Missing: {msg.missing_keys} | Unexpected: {msg.unexpected_keys}"
            )

    def _apply_partial_freeze(self, unfreeze_from_block: int) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

        for idx, block in enumerate(self.backbone.blocks):
            if idx >= unfreeze_from_block:
                for param in block.parameters():
                    param.requires_grad = True

        for attr in ("fc_norm", "norm"):
            mod = getattr(self.backbone, attr, None)
            if mod is not None:
                for param in mod.parameters():
                    param.requires_grad = True

    def get_optimizer_param_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float,
    ) -> List[Dict]:
        """Differential LR with weight_decay=0.0 on biases, norms, and CoralLayer.bias."""
        bb_decay, bb_no_decay = [], []
        hd_decay, hd_no_decay = [], []

        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1 or name.endswith(".bias") or "norm" in name:
                bb_no_decay.append(param)
            else:
                bb_decay.append(param)

        for module in (self.neck, self.head):
            for name, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim == 1 or name.endswith(".bias") or "norm" in name:
                    hd_no_decay.append(param)
                else:
                    hd_decay.append(param)

        return [
            {"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group": "backbone"},
            {"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "group": "backbone"},
            {"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay, "group": "head"},
            {"params": hd_no_decay, "lr": head_lr, "weight_decay": 0.0, "group": "head"},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        proj = self.neck(feats)
        out = self.head(proj)
        if self.head_type == "regression":
            return out.squeeze(-1)
        return out
