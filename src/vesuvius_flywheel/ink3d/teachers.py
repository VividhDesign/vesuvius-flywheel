"""Pure Python 3.12+ PyTorch inference adapters for official ScrollPrize teacher checkpoints.

Supports:
- ``scrollprize/stos`` (``stos-25.57m-linear-fs4.pt``): native 3D volumetric U-Net + spacing FiLM
- ``scrollprize/ink_9um`` (``hybrid_3d2d-seed42/43``): LocalDepthFusionStem + 2D ResNet-D U-Net
- ``scrollprize/hecate`` (``hecate_9.6um.pth`` / ``hecate.py``): ResNet-152 canonical 2D + 3D slab model
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.io.hf_hub import download_pinned_weight
from vesuvius_flywheel.progress.consensus_distiller import rescale_ink9um_prediction


# ============================================================================
# Shared normalization & tiling helpers
# ============================================================================


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def _hann_window_2d(h: int, w: int, device: torch.device, min_w: float = 1e-3) -> torch.Tensor:
    wh = torch.hann_window(h, periodic=False, dtype=torch.float32, device=device)
    ww = torch.hann_window(w, periodic=False, dtype=torch.float32, device=device)
    win = wh[:, None] * ww[None, :]
    return (win / win.max().clamp_min(1e-8)).clamp_min(min_w)


def robust_mad_normalize(
    arr: np.ndarray,
    *,
    lower: float = 1.0,
    upper: float = 99.0,
    nonzero: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Match ``vc_reader``/``vesuvius`` ``robust_mad`` percentile-clipped MAD normalization."""
    x = np.asarray(arr, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    mask = (x != 0) if nonzero else np.ones(x.shape, dtype=bool)
    vals = x[mask]
    if vals.size == 0:
        return out
    lo, hi = np.percentile(vals, [float(lower), float(upper)])
    clipped = np.clip(vals, lo, hi)
    med = float(np.median(clipped))
    mad = float(np.median(np.abs(clipped - med)))
    scale = 1.4826 * mad
    if scale < eps:
        std = float(np.std(clipped))
        scale = std if std >= eps else max(float(hi - lo), 1.0)
    out[mask] = (clipped - med) / float(scale)
    return out


def _normalize_to_uint8_divisor(raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    f = arr.astype(np.float32)
    if f.size > 0 and float(f.max()) > 1.5:
        return f / 255.0
    return f


# ============================================================================
# 1. STOS Teacher Adapter (scrollprize/stos)
# ============================================================================


_STOS_STAGES = 6
_STOS_BLOCKS = {"residual": (1, 3, 4, 6, 6, 6), "plain": (2, 2, 2, 2, 2, 2)}
_STOS_JOIN_CONVS = {"residual": 1, "plain": 2}
_STOS_DEEPEST_STRIDE = 2 ** (_STOS_STAGES - 1)  # 32
_STOS_BLOCK = _STOS_DEEPEST_STRIDE // 2         # 16
_STOS_FILM_HIDDEN = 16
_STOS_SLOPE = 0.01
_STOS_ATTN_HEADS = 4
_STOS_MLP_RATIO = 4
_STOS_INK_WIDTH = 64
_STOS_INK_PROTOTYPES = 8
_STOS_TEMP = 0.1


class _StosNorm(nn.Module):
    def __init__(self, channels: int, norm: str, gain: float) -> None:
        super().__init__()
        self.norm = norm
        if norm == "plain":
            self.gain_C = nn.Parameter(torch.full((channels,), gain))
            self.offset_C = nn.Parameter(torch.zeros(channels))
        else:
            self.film = nn.Sequential(
                nn.Linear(1, _STOS_FILM_HIDDEN),
                nn.GELU(),
                nn.Linear(_STOS_FILM_HIDDEN, 2 * channels),
            )

    def forward(self, x: torch.Tensor, spacing_v: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        var = (x - mean).square().mean(dim=(2, 3, 4), keepdim=True)
        normed = (x - mean) / torch.sqrt(var + 1e-5)
        if self.norm == "plain":
            return self.gain_C[:, None, None, None] * normed + self.offset_C[:, None, None, None]
        gain, offset = self.film(torch.log2(spacing_v[:, None]).to(x.dtype)).chunk(2, dim=1)
        return (1.0 + gain[:, :, None, None, None]) * normed + offset[:, :, None, None, None]


class _StosConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, stride: int, norm: str, bias: bool = True, gain: float = 1.0) -> None:
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, k, stride=stride, padding=k // 2, bias=bias)
        self.norm = _StosNorm(c_out, norm, gain)

    def forward(self, x: torch.Tensor, spacing_v: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x), spacing_v)


class _StosPlainBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, norm: str) -> None:
        super().__init__()
        self.convolution = _StosConv(c_in, c_out, 3, stride, norm)

    def forward(self, x: torch.Tensor, spacing_v: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(self.convolution(x, spacing_v), _STOS_SLOPE)


class _StosResidualBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, norm: str) -> None:
        super().__init__()
        self.stride = stride
        self.first = _StosConv(c_in, c_out, 3, stride, norm)
        self.second = _StosConv(c_out, c_out, 3, 1, norm, gain=0.0)
        self.projection = _StosConv(c_in, c_out, 1, 1, norm, bias=False) if c_in != c_out else None

    def forward(self, x: torch.Tensor, spacing_v: torch.Tensor) -> torch.Tensor:
        skip = x if self.stride == 1 else F.avg_pool3d(x, self.stride)
        if self.projection is not None:
            skip = self.projection(skip, spacing_v)
        first = F.leaky_relu(self.first(x, spacing_v), _STOS_SLOPE)
        return F.leaky_relu(self.second(first, spacing_v) + skip, _STOS_SLOPE)


class _StosEncoder(nn.Module):
    def __init__(self, kind: str, widths: tuple[int, ...], blocks: tuple[int, ...], stem: str, norm: str, standardization: str) -> None:
        super().__init__()
        self.standardization = standardization
        block_cls = _StosResidualBlock if kind == "residual" else _StosPlainBlock
        strides, first = ([2, 2], 2) if stem == "strided" else ([1] if kind == "residual" else [], 0)
        ch = 2
        stem_layers = []
        for idx, st in enumerate(strides):
            stem_layers.append(_StosPlainBlock(ch, widths[idx], st, norm))
            ch = widths[idx]
        self.stem = nn.ModuleList(stem_layers)
        stages = []
        for s in range(first, _STOS_STAGES):
            layers = [block_cls(ch, widths[s], 1 if s == first else 2, norm)]
            layers.extend(block_cls(widths[s], widths[s], 1, norm) for _ in range(blocks[s] - 1))
            stages.append(nn.ModuleList(layers))
            ch = widths[s]
        self.stages = nn.ModuleList(stages)

    def forward(self, ct: torch.Tensor, valid: torch.Tensor, spacing_v: torch.Tensor) -> list[torch.Tensor]:
        if self.standardization == "none":
            shown = torch.where(valid, ct, 0.0)
        else:
            seen = valid.to(ct.dtype)
            cnt = seen.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
            mu = (ct * seen).sum(dim=(1, 2, 3), keepdim=True) / cnt
            var = ((ct - mu).square() * seen).sum(dim=(1, 2, 3), keepdim=True) / cnt
            shown = torch.where(valid, (ct - mu) / (var + 1e-6).sqrt(), 0.0)
        x = torch.stack([shown, valid.to(ct.dtype)], dim=1)
        for layer in self.stem:
            x = layer(x, spacing_v)
        maps = []
        for stage in self.stages:
            for layer in stage:
                x = layer(x, spacing_v)
            maps.append(x)
        return maps


class _StosJoin(nn.Module):
    def __init__(self, deep: int, shallow: int, convolutions: int, norm: str) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(deep, shallow, 2, stride=2)
        self.blocks = nn.ModuleList(
            [_StosPlainBlock(2 * shallow if i == 0 else shallow, shallow, 1, norm) for i in range(convolutions)]
        )

    def forward(self, deep: torch.Tensor, skip: torch.Tensor, spacing_v: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.up(deep), skip], dim=1)
        for block in self.blocks:
            x = block(x, spacing_v)
        return x


class _StosDecoder(nn.Module):
    def __init__(self, kind: str, widths: tuple[int, ...], norm: str, field_width: int, field_stride: int) -> None:
        super().__init__()
        self.field_stride = field_stride
        joins = 1 + int(math.log2(_STOS_BLOCK // field_stride))
        self.joins = nn.ModuleList(
            [_StosJoin(widths[_STOS_STAGES - 1 - i], widths[_STOS_STAGES - 2 - i], _STOS_JOIN_CONVS[kind], norm) for i in range(joins)]
        )
        self.field = nn.Conv3d(widths[_STOS_STAGES - 1 - joins], field_width, 1)

    def forward(self, maps: list[torch.Tensor], spacing_v: torch.Tensor) -> torch.Tensor:
        x = self.joins[0](maps[-1], maps[-2], spacing_v)
        for join, skip in zip(self.joins[1:], maps[-3 : -2 - len(self.joins) : -1]):
            x = join(x, skip, spacing_v)
        return self.field(x)


class _StosLinearInk(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(field_width, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.linear(feats)[:, 0]


class _StosInkVectors(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.map = nn.Linear(field_width, _STOS_INK_WIDTH, bias=False)
        self.prototype_SLK = nn.Parameter(torch.empty(2, _STOS_INK_PROTOTYPES, _STOS_INK_WIDTH))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.map(feats), dim=1)


class _StosAttentionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.mixed = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, _STOS_MLP_RATIO * width), nn.GELU(), nn.Linear(_STOS_MLP_RATIO * width, width))

    def forward(self, x: torch.Tensor, encoding: torch.Tensor) -> torch.Tensor:
        v, n, c = x.shape
        read = self.attention_norm(x) + encoding
        q, k, val = (
            self.query_key_value(read)
            .view(v, n, 3, _STOS_ATTN_HEADS, c // _STOS_ATTN_HEADS)
            .permute(2, 0, 3, 1, 4)
        )
        attn = F.scaled_dot_product_attention(q, k, val)
        x = x + self.mixed(attn.transpose(1, 2).reshape(v, n, c))
        return x + self.mlp(self.mlp_norm(x))


class _StosNet(nn.Module):
    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        net = str(settings.get("net", settings.get("kind", "residual")))
        widths = tuple(int(v) for v in settings.get("widths", (16, 32, 64, 128, 160, 160)))
        blocks = tuple(int(v) for v in settings["blocks"]) if settings.get("blocks") else _STOS_BLOCKS[net]
        stem = str(settings.get("stem", "strided"))
        norm = str(settings.get("norm", "spacing"))
        field_width = int(settings.get("field_width", 48))
        self.field_stride = int(settings.get("field_stride", 4))
        attn_layers = int(settings.get("attention", 0))
        standardization = str(settings.get("standardization", "none"))
        ink_head = str(settings.get("ink_head", "linear"))
        self.view_side = int(settings.get("view_side", 128))
        self.encoder = _StosEncoder(net, widths, blocks, stem, norm, standardization)
        self.attention = nn.ModuleList([_StosAttentionBlock(widths[-1]) for _ in range(attn_layers)])
        self.decoder = _StosDecoder(net, widths, norm, field_width, self.field_stride)
        self.ink: nn.Module = _StosLinearInk(field_width) if ink_head == "linear" else _StosInkVectors(field_width)

    def forward(self, ct: torch.Tensor, valid: torch.Tensor, spacing_v: torch.Tensor | None = None) -> torch.Tensor:
        if spacing_v is None:
            spacing_v = torch.ones(ct.shape[0], dtype=torch.float64, device=ct.device)
        maps = self.encoder(ct, valid, spacing_v)
        if len(self.attention) > 0:
            deep = maps[-1]
            v, c, *sides = deep.shape
            freq_cnt = c // 6
            freqs = 10_000.0 ** (-torch.arange(freq_cnt, device=deep.device, dtype=torch.float64) / freq_cnt)
            axes = torch.meshgrid(*[torch.arange(n, device=deep.device, dtype=torch.float64) for n in sides], indexing="ij")
            ang = torch.stack([ax.flatten() for ax in axes], dim=1)[:, :, None] * freqs
            enc = F.pad(torch.cat([ang.sin().flatten(1), ang.cos().flatten(1)], dim=1), (0, c - 6 * freq_cnt)).to(deep.dtype)
            xv = deep.flatten(2).transpose(1, 2)
            for blk in self.attention:
                xv = blk(xv, enc)
            maps[-1] = xv.transpose(1, 2).reshape(v, c, *sides)
        return self.decoder(maps, spacing_v)

    def field_to_logits(self, field: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
        b, c, d, h, w = field.shape
        flat = field.permute(0, 2, 3, 4, 1).reshape(-1, c)
        if isinstance(self.ink, _StosLinearInk):
            logits = self.ink(flat).view(b, d, h, w)
        else:
            u = self.ink(flat)
            proto = F.normalize(self.ink.prototype_SLK, dim=2)
            l_qs = (u @ proto.flatten(0, 1).mT / _STOS_TEMP).unflatten(1, proto.shape[:2]).logsumexp(dim=2)
            logits = (l_qs[:, 1] - l_qs[:, 0]).view(b, d, h, w)
        if (d, h, w) != target_size:
            logits = F.interpolate(logits[:, None], size=target_size, mode="trilinear", align_corners=True)[:, 0]
        return logits


class StosTeacher:
    """Wrapper around `scrollprize/stos` for 3D volumetric inference (CPU/MPS/CUDA)."""

    def __init__(self, checkpoint_path: str | Path, *, device: torch.device | str = "cpu") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.settings: dict[str, Any] = dict(ckpt["settings"])
        self.model = _StosNet(self.settings)
        state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["teacher"].items()}
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).eval().to(self.device)

    @classmethod
    def from_pinned(cls, *, cache_dir: Path | str = "checkpoints", device: torch.device | str = "cpu") -> "StosTeacher":
        ComplianceFirewall.verify_pretrained_checkpoint("scrollprize/stos", trained_on_reserved_regions=False)
        p = download_pinned_weight("scrollprize/stos", "stos-25.57m-linear-fs4.pt", cache_dir=cache_dir)
        return cls(p, device=device)

    @torch.inference_mode()
    def predict_volume(
        self,
        raw_zyx: np.ndarray,
        *,
        step: int | None = None,
        spacing_scale: float = 1.0,
    ) -> np.ndarray:
        """Predict dense 3D ink probability map `(D, H, W)` in `[0, 1]`."""
        arr = np.asarray(raw_zyx)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D ZYX volume, got {arr.shape}")
        side = self.model.view_side
        st = step or max(32, side // 2)
        vd, vh, vw = arr.shape
        pd, ph, pw = max(side, ((vd + 31) // 32) * 32), max(side, ((vh + 31) // 32) * 32), max(side, ((vw + 31) // 32) * 32)
        normed = _normalize_to_uint8_divisor(arr)
        valid_np = arr != 0

        pad_val = np.zeros((pd, ph, pw), dtype=np.float32)
        pad_msk = np.zeros((pd, ph, pw), dtype=bool)
        pad_val[:vd, :vh, :vw] = normed
        pad_msk[:vd, :vh, :vw] = valid_np

        # Tile into (side, side, side) subvolumes with separable Hann window blending
        win_1d = torch.hann_window(side, periodic=False, dtype=torch.float32, device=self.device).clamp_min(1e-3)
        win_3d = win_1d[:, None, None] * win_1d[None, :, None] * win_1d[None, None, :]
        acc = torch.zeros((pd, ph, pw), dtype=torch.float32, device=self.device)
        wsum = torch.zeros((pd, ph, pw), dtype=torch.float32, device=self.device)

        sz_list = _tile_starts(pd, side, st)
        sy_list = _tile_starts(ph, side, st)
        sx_list = _tile_starts(pw, side, st)
        spacing_v = torch.tensor([float(spacing_scale)], dtype=torch.float32, device=self.device)
        for z0 in sz_list:
            for y0 in sy_list:
                for x0 in sx_list:
                    ct_t = torch.from_numpy(pad_val[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side])[None].to(self.device)
                    m_t = torch.from_numpy(pad_msk[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side])[None].to(self.device)
                    if not m_t.any():
                        continue
                    field = self.model(ct_t, m_t, spacing_v=spacing_v)
                    logits = self.model.field_to_logits(field, (side, side, side))[0]
                    probs = torch.sigmoid(logits)
                    acc[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side] += probs * win_3d
                    wsum[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side] += win_3d

        out = (acc / wsum.clamp_min(1e-6))[:vd, :vh, :vw].cpu().numpy()
        out[~valid_np] = 0.0
        return out


# ============================================================================
# 2. INK_9UM Teacher Adapter (scrollprize/ink_9um)
# ============================================================================


class _LocalDepthFusionStem(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        weights = torch.softmax(self.attention_logits(feats).float(), dim=2).to(feats.dtype)
        att_pool = (feats * weights).sum(dim=2)
        max_pool = feats.amax(dim=2)
        return torch.cat([att_pool, max_pool], dim=1)


class _ConvNormLeaky2d(nn.Module):
    """Exact replica of ``ConvDropoutNormReLU`` in 2D matching both attribute and Sequential state_dict keys."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, bias: bool = True, nonlin: bool = True) -> None:
        super().__init__()
        ops: list[nn.Module] = []
        self.conv = nn.Conv2d(c_in, c_out, k, stride=stride, padding=(k - 1) // 2, bias=bias)
        ops.append(self.conv)
        self.norm = nn.InstanceNorm2d(c_out, eps=1e-5, affine=True)
        ops.append(self.norm)
        if nonlin:
            self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class _BasicBlockD2d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, bias: bool = True) -> None:
        super().__init__()
        self.conv1 = _ConvNormLeaky2d(c_in, c_out, 3, stride=stride, bias=bias, nonlin=True)
        self.conv2 = _ConvNormLeaky2d(c_out, c_out, 3, stride=1, bias=bias, nonlin=False)
        self.nonlin2 = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
        if stride != 1 or c_in != c_out:
            ops: list[nn.Module] = []
            if stride != 1:
                ops.append(nn.AvgPool2d(stride, stride))
            if c_in != c_out:
                ops.append(_ConvNormLeaky2d(c_in, c_out, 1, stride=1, bias=False, nonlin=False))
            self.skip: nn.Module | None = nn.Sequential(*ops)
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.skip is None else self.skip(x)
        out = self.conv2(self.conv1(x)) + res
        return self.nonlin2(out)


class _ResidualStage2d(nn.Module):
    def __init__(self, n_blocks: int, c_in: int, c_out: int, stride: int, bias: bool = True) -> None:
        super().__init__()
        blocks = [_BasicBlockD2d(c_in, c_out, stride=stride, bias=bias)]
        blocks.extend(_BasicBlockD2d(c_out, c_out, stride=1, bias=bias) for _ in range(n_blocks - 1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _ConvStage2d(nn.Module):
    def __init__(self, c_in: int, c_out: int, bias: bool = True) -> None:
        super().__init__()
        self.convs = nn.Sequential(_ConvNormLeaky2d(c_in, c_out, 3, stride=1, bias=bias, nonlin=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _Ink9umEncoder2d(nn.Module):
    def __init__(self, features: tuple[int, ...] = (32, 64, 128, 256, 320, 320), blocks: tuple[int, ...] = (1, 3, 4, 6, 6, 6)) -> None:
        super().__init__()
        self.stem = _ConvStage2d(features[0], features[0], bias=True)
        # Keep key `stem.convs.0` matching StackedConvBlocks
        strides = (1, 2, 2, 2, 2, 2)
        stages = []
        c_in = features[0]
        for f, nb, st in zip(features, blocks, strides):
            stages.append(_ResidualStage2d(nb, c_in, f, stride=st, bias=True))
            c_in = f
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return skips


class _Ink9umDecoder2d(nn.Module):
    def __init__(self, features: tuple[int, ...] = (32, 64, 128, 256, 320, 320)) -> None:
        super().__init__()
        stages = []
        transp = []
        n = len(features)
        for s in range(1, n):
            below = features[-s]
            skip = features[-(s + 1)]
            transp.append(nn.ConvTranspose2d(below, skip, kernel_size=2, stride=2, bias=True))
            stages.append(_ConvStage2d(2 * skip, skip, bias=True))
        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transp)

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor:
        x = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](x)
            x = torch.cat([x, skips[-(s + 2)]], dim=1)
            x = self.stages[s](x)
        return x


class _Ink9umBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared_encoder = _Ink9umEncoder2d()
        self.shared_decoder = _Ink9umDecoder2d()
        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(32, 1, kernel_size=1, bias=True)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shared_decoder(self.shared_encoder(x))
        return self.task_heads["ink"](feat)


class _Ink9umNet(nn.Module):
    def __init__(self, input_depth: int = 17, stem_channels: int = 16) -> None:
        super().__init__()
        self.input_depth = int(input_depth)
        self.depth_fusion = _LocalDepthFusionStem(channels=stem_channels)
        self.network = _Ink9umBody()

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        return self.network(self.depth_fusion(image_bczyx))


class Ink9umTeacher:
    """Exact pure-PyTorch inference wrapper for `scrollprize/ink_9um` checkpoints."""

    def __init__(self, checkpoint_path: str | Path, *, device: torch.device | str = "cpu") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.patch_size = tuple(int(v) for v in cfg["patch_size"])  # (17, 128, 128)
        stem_ch = int(cfg["model_config"].get("stem_channels", 16))
        self.model = _Ink9umNet(input_depth=self.patch_size[0], stem_channels=stem_ch)
        raw_sd = ckpt["model"]
        state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in raw_sd.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).eval().to(self.device)

    @classmethod
    def from_pinned(
        cls,
        *,
        seed: int = 42,
        cache_dir: Path | str = "checkpoints",
        device: torch.device | str = "cpu",
    ) -> "Ink9umTeacher":
        ComplianceFirewall.verify_pretrained_checkpoint("scrollprize/ink_9um", trained_on_reserved_regions=False)
        fname = f"hybrid_3d2d-seed{int(seed)}/step-075000.pth"
        p = download_pinned_weight("scrollprize/ink_9um", fname, cache_dir=cache_dir)
        return cls(p, device=device)

    @torch.inference_mode()
    def predict_surface_volume(
        self,
        slab_dhw: np.ndarray,
        *,
        z_start: int | None = None,
        stride: int = 64,
        batch_size: int = 8,
        rescale_smoothing: bool = True,
    ) -> np.ndarray:
        """Predict 2D ink probabilities `(H, W)` from a flattened `(D, H, W)` surface volume."""
        arr = np.asarray(slab_dhw)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (D, H, W) surface volume, got {arr.shape}")
        d_req, p_h, p_w = self.patch_size
        d, h, w = arr.shape
        if d < d_req:
            raise ValueError(f"Surface depth {d} < required depth {d_req}")
        z0 = (d - d_req) // 2 if z_start is None else int(z_start)
        if z0 < 0 or z0 + d_req > d:
            raise ValueError(f"Invalid z_start={z0} for depth={d}, window={d_req}")

        sub = arr[z0 : z0 + d_req]
        ph_pad = max(p_h, ((h + 31) // 32) * 32)
        pw_pad = max(p_w, ((w + 31) // 32) * 32)
        padded = np.zeros((d_req, ph_pad, pw_pad), dtype=arr.dtype)
        padded[:, :h, :w] = sub

        win = _hann_window_2d(p_h, p_w, self.device)
        acc = torch.zeros((ph_pad, pw_pad), dtype=torch.float32, device=self.device)
        wsum = torch.zeros((ph_pad, pw_pad), dtype=torch.float32, device=self.device)

        origins = [(y, x) for y in _tile_starts(ph_pad, p_h, stride) for x in _tile_starts(pw_pad, p_w, stride)]
        for start in range(0, len(origins), batch_size):
            batch_origins = origins[start : start + batch_size]
            patches = []
            kept = []
            for y, x in batch_origins:
                crop = padded[:, y : y + p_h, x : x + p_w]
                if not crop.any():
                    continue
                patches.append(robust_mad_normalize(crop, lower=1.0, upper=99.0, nonzero=True))
                kept.append((y, x))
            if not patches:
                continue
            inp = torch.from_numpy(np.stack(patches, axis=0)[:, None]).to(self.device)
            logits = self.model(inp)[:, 0]
            probs = torch.sigmoid(logits)
            for pr, (y, x) in zip(probs, kept):
                acc[y : y + p_h, x : x + p_w] += pr * win
                wsum[y : y + p_h, x : x + p_w] += win

        prob_2d = np.zeros((h, w), dtype=np.float32)
        num = acc[:h, :w].cpu().numpy()
        den = wsum[:h, :w].cpu().numpy()
        valid_yx = den > 0
        prob_2d[valid_yx] = num[valid_yx] / den[valid_yx]
        if rescale_smoothing:
            prob_2d[valid_yx] = rescale_ink9um_prediction(prob_2d[valid_yx])
        return prob_2d


# ============================================================================
# 3. HECATE Teacher Adapter (scrollprize/hecate)
# ============================================================================


_HECATE_MODULE_CACHE: dict[str, Any] = {}


def _load_hecate_module(hecate_py_path: str | Path) -> Any:
    key = str(Path(hecate_py_path).resolve())
    if key in _HECATE_MODULE_CACHE:
        return _HECATE_MODULE_CACHE[key]
    loader = importlib.machinery.SourceFileLoader("_scrollprize_hecate", key)
    spec = importlib.util.spec_from_loader("_scrollprize_hecate", loader)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Hecate module from {key}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _HECATE_MODULE_CACHE[key] = mod
    return mod


class HecateTeacher:
    """Wrapper around `scrollprize/hecate` (`hecate_9.6um.pth`) for 2D & 3D predictions."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        hecate_py_path: str | Path,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.hecate_py_path = Path(hecate_py_path)
        self.device = torch.device(device)
        mod = _load_hecate_module(self.hecate_py_path)
        self.model = mod.load_model(str(self.checkpoint_path), device=str(self.device))
        self.patch_size = tuple(int(v) for v in self.model.patch_size)
        self.divisor = float(self.model.divisor)

    @classmethod
    def from_pinned(
        cls,
        *,
        cache_dir: Path | str = "checkpoints",
        device: torch.device | str = "cpu",
        purpose: str = "teacher_inference",
    ) -> "HecateTeacher":
        # Hecate is blocked as a teacher for 3D Ink training (see CHECKPOINT_STATUS). Pass
        # purpose="eval_inspection" to load it for inspection; its outputs must not feed training.
        ComplianceFirewall.verify_pretrained_checkpoint(
            "scrollprize/hecate", trained_on_reserved_regions=False, purpose=purpose
        )
        py_path = download_pinned_weight("scrollprize/hecate", "hecate.py", cache_dir=cache_dir)
        pth_path = download_pinned_weight("scrollprize/hecate", "hecate_9.6um.pth", cache_dir=cache_dir)
        return cls(pth_path, py_path, device=device)

    @torch.inference_mode()
    def predict_surface_volume(
        self,
        slab_dhw: np.ndarray,
        *,
        z_start: int | None = None,
        reverse: bool = False,
        stride: int = 32,
        batch_size: int = 4,
        three_d: bool = False,
    ) -> np.ndarray:
        """Predict 2D `(H, W)` or central-16 3D `(D, H, W)` Hecate probabilities."""
        arr = np.asarray(slab_dhw)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (D, H, W) surface volume, got {arr.shape}")
        d_req, p_h, p_w = self.patch_size
        d, h, w = arr.shape
        if d < d_req:
            raise ValueError(f"Surface depth {d} < required Hecate depth {d_req}")

        z0 = (d - d_req) // 2 if z_start is None else int(z_start)
        sub = arr[z0 : z0 + d_req]
        if reverse:
            sub = sub[::-1]
        sub_norm = (_normalize_to_uint8_divisor(sub) * 255.0) / self.divisor

        ph_pad = max(p_h, h)
        pw_pad = max(p_w, w)
        padded = np.zeros((d_req, ph_pad, pw_pad), dtype=np.float32)
        padded[:, :h, :w] = sub_norm

        win = _hann_window_2d(p_h, p_w, self.device)
        out_shape = (d_req, ph_pad, pw_pad) if three_d else (ph_pad, pw_pad)
        acc = torch.zeros(out_shape, dtype=torch.float32, device=self.device)
        wsum = torch.zeros((ph_pad, pw_pad), dtype=torch.float32, device=self.device)

        origins = [(y, x) for y in _tile_starts(ph_pad, p_h, stride) for x in _tile_starts(pw_pad, p_w, stride)]
        for start in range(0, len(origins), batch_size):
            batch_origins = origins[start : start + batch_size]
            patches = []
            supports = []
            kept = []
            for y, x in batch_origins:
                crop = padded[:, y : y + p_h, x : x + p_w]
                if not crop.any():
                    continue
                patches.append(crop)
                supports.append(crop.any(axis=0))
                kept.append((y, x))
            if not patches:
                continue
            img_t = torch.from_numpy(np.stack(patches, axis=0)[:, None]).to(self.device)
            sup_np = np.stack(supports, axis=0)
            sup_t = torch.from_numpy(sup_np).to(self.device)
            if three_d:
                logits = self.model.forward_3d(img_t)[:, 0]
                probs = torch.sigmoid(logits) * sup_t[:, None]
                for pr, (y, x) in zip(probs, kept):
                    acc[:, y : y + p_h, x : x + p_w] += pr * win[None]
                    wsum[y : y + p_h, x : x + p_w] += win
            else:
                valid_t = sup_t[:, None, None].expand(-1, 1, d_req, -1, -1)
                logits = self.model(img_t, valid_t)[:, 0]
                probs = torch.sigmoid(logits) * sup_t
                for pr, (y, x) in zip(probs, kept):
                    acc[y : y + p_h, x : x + p_w] += pr * win
                    wsum[y : y + p_h, x : x + p_w] += win

        den = wsum[:h, :w].cpu().numpy()
        valid_yx = den > 0
        if three_d:
            out_3d = np.zeros((d, h, w), dtype=np.float32)
            sl_acc = acc[:, :h, :w].cpu().numpy()
            prob_sub = np.zeros((d_req, h, w), dtype=np.float32)
            prob_sub[:, valid_yx] = sl_acc[:, valid_yx] / den[None, valid_yx]
            out_3d[z0 : z0 + d_req] = prob_sub[::-1] if reverse else prob_sub
            return out_3d
        prob_2d = np.zeros((h, w), dtype=np.float32)
        prob_2d[valid_yx] = acc[:h, :w].cpu().numpy()[valid_yx] / den[valid_yx]
        return prob_2d
