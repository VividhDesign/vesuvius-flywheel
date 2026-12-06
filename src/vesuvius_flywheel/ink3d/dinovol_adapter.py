"""DINOVOL v2 backbone adapter with optional LoRA adaptation on the last transformer blocks."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping

from dinovol_2.model.model import DinoVitStudentTeacher, _upgrade_weight_norm_state_dict_keys
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall

DINOVOL_V2_PARIS4_CONFIG: dict[str, Any] = {
    "input_channels": 1,
    "global_crops_size": [128, 128, 128],
    "local_crops_size": [64, 64, 64],
    "embed_dim": 864,
    "patch_size": [8, 8, 8],
    "embedding_type": "default",
    "deeper_embed_patch_chunk_size": None,
    "deeper_embed_batch_chunk_size": 1,
    "depth": 24,
    "num_heads": 16,
    "qkv_bias": True,
    "qkv_fused": True,
    "mlp_ratio": 8.0 / 3.0,
    "swiglu_mlp": True,
    "scale_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.0,
    "drop_path_uniform": False,
    "init_values": None,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "grad_checkpointing": False,
    "block_chunks": 0,
    "rope_type": "mixed",
    "rope_kwargs": {
        "base": 100.0,
        "normalize_coords": "separate",
        "shift_coords": 0.05,
        "jitter_coords": 1.05,
        "rescale_coords": 2.0,
    },
    "model_type": "v2",
}

DINOVOL_V2_TINY_CONFIG: dict[str, Any] = {
    **DINOVOL_V2_PARIS4_CONFIG,
    "global_crops_size": [64, 64, 64],
    "local_crops_size": [32, 32, 32],
    "embed_dim": 96,
    "patch_size": [8, 8, 8],
    "depth": 4,
    "num_heads": 4,
}


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper keeping the pretrained linear weights frozen."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + self.scaling * (self.lora_b @ self.lora_a)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b)
        return out + self.scaling * delta


def _extract_teacher_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    if "teacher" in checkpoint and isinstance(checkpoint["teacher"], Mapping):
        raw = checkpoint["teacher"]
    elif "teacher_backbone" in checkpoint and isinstance(checkpoint["teacher_backbone"], Mapping):
        raw = checkpoint["teacher_backbone"]
    elif "model" in checkpoint and isinstance(checkpoint["model"], Mapping):
        raw = checkpoint["model"]
    elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
        raw = checkpoint["state_dict"]
    else:
        raw = checkpoint
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        name = k.removeprefix("_orig_mod.").removeprefix("teacher.").removeprefix("backbone.")
        if any(name.startswith(p) for p in ("dino_head.", "ibot_head.")):
            continue
        cleaned[name] = v
    return _upgrade_weight_norm_state_dict_keys(cleaned)


class DinovolContextStream(nn.Module):
    """Wraps ScrollPrize's 3D DINOVOL v2 EVA backbone to produce dense 3D patch embeddings.

    Patch embeddings for an input volume `(B, 1, D, H, W)` (divisible by `patch_size=(8,8,8)`)
    are returned as `(B, embed_dim, D//8, H//8, W//8)`.
    """

    def __init__(
        self,
        backbone_config: Mapping[str, Any] | None = None,
        *,
        checkpoint_path: str | Path | None = None,
        source_repo: str = "scrollprize/dinovol_v2_ps8_with_paris4_352500",
        freeze_backbone: bool = True,
        lora_last_n_blocks: int = 4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        ComplianceFirewall.verify_pretrained_checkpoint(source_repo, trained_on_reserved_regions=True)
        cfg = copy.deepcopy(dict(backbone_config or DINOVOL_V2_PARIS4_CONFIG))
        self._use_grad_checkpointing = bool(grad_checkpointing)
        # Keep upstream backbone checkpointing off because upstream dinov2_eva passes
        # keyword args (`rope=...`) without `use_reentrant=False`; we checkpoint safely below.
        cfg["grad_checkpointing"] = False
        self.backbone_config = cfg
        self.backbone = DinoVitStudentTeacher._build_backbone(cfg)
        self.embed_dim = int(cfg["embed_dim"])
        self.patch_size = tuple(int(p) for p in cfg["patch_size"])
        self.freeze_backbone = bool(freeze_backbone)

        if checkpoint_path is not None:
            self.load_weights(checkpoint_path)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.lora_blocks = int(lora_last_n_blocks)
        if self.lora_blocks > 0:
            self._inject_lora(last_n=self.lora_blocks, rank=lora_rank, alpha=lora_alpha)

    def load_weights(self, checkpoint_path: str | Path) -> None:
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        state = _extract_teacher_state_dict(ckpt)
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        # Allow mask_token if slim backbone omits it
        real_missing = [k for k in missing if "mask_token" not in k]
        if real_missing or unexpected:
            raise RuntimeError(
                f"DINOVOL checkpoint mismatch at {checkpoint_path}: missing={real_missing}, unexpected={unexpected}"
            )

    def _inject_lora(self, *, last_n: int, rank: int, alpha: float) -> None:
        blocks = list(self.backbone.blocks)
        target_blocks = blocks[-min(last_n, len(blocks)) :]
        for blk in target_blocks:
            attn = blk.attn
            if getattr(attn, "qkv", None) is not None and isinstance(attn.qkv, nn.Linear):
                attn.qkv = LoRALinear(attn.qkv, rank=rank, alpha=alpha)
            if getattr(attn, "proj", None) is not None and isinstance(attn.proj, nn.Linear):
                attn.proj = LoRALinear(attn.proj, rank=rank, alpha=alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, h, w = x.shape[2:]
        pd, ph, pw = self.patch_size
        if d % pd != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Input spatial shape {(d, h, w)} must be divisible by DINOVOL patch_size {self.patch_size}"
            )
        has_grad = any(p.requires_grad for p in self.backbone.parameters())
        if not has_grad:
            with torch.no_grad():
                feats = self.backbone.forward_features(x, masks=None, view_kind="global")
            patch_tokens = feats["x_norm_patchtokens"]
        elif self.freeze_backbone and self.lora_blocks > 0 and len(self.backbone.blocks) > self.lora_blocks:
            # All parameters before the last `lora_blocks` are frozen -> run prefix in no_grad
            n_frozen = len(self.backbone.blocks) - self.lora_blocks
            with torch.no_grad():
                xt, rot_pos_embed, rope_shape = self.backbone.prepare_tokens_with_masks(x, None, view_kind="global")
                rope_coords = self.backbone._get_shared_per_block_rope_coords(rope_shape)
                for blk in self.backbone.blocks[:n_frozen]:
                    xt = blk(xt, rope=rot_pos_embed, rope_shape=rope_shape, rope_coords=rope_coords)
            for blk in self.backbone.blocks[n_frozen:]:
                if self._use_grad_checkpointing and self.training:
                    xt = grad_checkpoint(
                        lambda inp, _blk=blk: _blk(inp, rope=rot_pos_embed, rope_shape=rope_shape, rope_coords=rope_coords),
                        xt,
                        use_reentrant=False,
                    )
                else:
                    xt = blk(xt, rope=rot_pos_embed, rope_shape=rope_shape, rope_coords=rope_coords)
            xt = self.backbone.norm(xt)
            patch_tokens = xt[:, self.backbone.num_prefix_tokens :]
        else:
            xt, rot_pos_embed, rope_shape = self.backbone.prepare_tokens_with_masks(x, None, view_kind="global")
            rope_coords = self.backbone._get_shared_per_block_rope_coords(rope_shape)
            for blk in self.backbone.blocks:
                if self._use_grad_checkpointing and self.training:
                    xt = grad_checkpoint(
                        lambda inp, _blk=blk: _blk(inp, rope=rot_pos_embed, rope_shape=rope_shape, rope_coords=rope_coords),
                        xt,
                        use_reentrant=False,
                    )
                else:
                    xt = blk(xt, rope=rot_pos_embed, rope_shape=rope_shape, rope_coords=rope_coords)
            xt = self.backbone.norm(xt)
            patch_tokens = xt[:, self.backbone.num_prefix_tokens :]
        gd, gh, gw = d // pd, h // ph, w // pw
        return (
            patch_tokens.transpose(1, 2)
            .reshape(x.shape[0], self.embed_dim, gd, gh, gw)
            .contiguous()
        )
