"""Neural network architectures and inference helpers for the 32x cerebellum pipeline.

Contains only inference-time model classes (`ResUNet2D` for Stage 1 layers & Stage 2B axial
keypoints, `GlobalLobuleUNet` for Stage 2 lobules + regime) matching the exact state_dict keys
of the released checkpoints.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mouse_brain_seg.cerebellum.lobule_postproc import (
    clean_tip_spills,
    merge_fused_anterior_lobules,
    remove_disconnected_islands,
)

LAYER_CLASSES: tuple[str, ...] = (
    "background",
    "molecular",
    "purkinje",
    "granular",
    "white_matter",
    "DCN",
)
NUM_LAYER_CLASSES = len(LAYER_CLASSES)

LAYER_PALETTE = np.array(
    [
        [15, 18, 26],
        [72, 169, 230],
        [255, 210, 48],
        [232, 86, 114],
        [166, 218, 149],
        [186, 122, 237],
    ],
    dtype=np.uint8,
)

CANON_LOBULES: tuple[str, ...] = (
    "background",
    "I/II",
    "III",
    "IV/V",
    "VI",
    "VII",
    "VIII",
    "IX",
    "X",
    "ABL",
    "ADL",
    "CEN",
    "INF",
    "POS",
)
NUM_LOB_CLASSES = len(CANON_LOBULES)
OUTPUT_LOBULES: tuple[str, ...] = (*CANON_LOBULES, "I/II/III")
OUTPUT_I_II_III_ID = NUM_LOB_CLASSES
CANON_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CANON_LOBULES)}
VERMIS_IDS = tuple(range(1, 9))
HEMI_IDS = tuple(range(9, 14))

LOB_PALETTE = np.array(
    [
        [15, 18, 26],
        [230, 85, 85],
        [242, 148, 65],
        [245, 210, 70],
        [120, 212, 96],
        [62, 196, 178],
        [72, 150, 240],
        [146, 110, 242],
        [232, 108, 206],
        [240, 110, 90],
        [245, 198, 74],
        [96, 206, 128],
        [72, 168, 240],
        [192, 114, 240],
    ],
    dtype=np.uint8,
)
FUSION_COLORS: dict[int, tuple[int, int, int]] = {
    OUTPUT_I_II_III_ID: (238, 120, 72),
}


def robust_norm(plane: np.ndarray) -> np.ndarray:
    """Per-section robust fluorescence normalization preserving dynamic range."""
    arr = plane.astype(np.float32)
    p1 = float(np.percentile(arr, 1.0))
    p995 = float(np.percentile(arr, 99.5))
    denom = max(p995 - p1, 1.0)
    x = np.clip((arr - p1) / denom, 0.0, 2.5)
    return np.log1p(3.0 * x) / math.log1p(3.0)


def resize_chw(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    out = np.empty((arr.shape[0], out_h, out_w), dtype=np.float32)
    for c in range(arr.shape[0]):
        out[c] = cv2.resize(arr[c], (out_w, out_h), interpolation=cv2.INTER_AREA)
    return out


def render_lobule_rgb(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    canon = mask < NUM_LOB_CLASSES
    rgb[canon] = LOB_PALETTE[mask[canon]]
    for fid, col in FUSION_COLORS.items():
        rgb[mask == fid] = col
    return rgb


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


class ResUNet2D(nn.Module):
    """5-stage 2D Residual U-Net used for Stage 1 (layers) and Stage 2B (axial keypoints)."""

    def __init__(
        self,
        in_ch: int = 3,
        num_classes: int = NUM_LAYER_CLASSES,
        widths: tuple[int, ...] = (32, 64, 128, 256, 384),
    ) -> None:
        super().__init__()
        w0, w1, w2, w3, w4 = widths
        self.enc0 = ResBlock(in_ch, w0)
        self.enc1 = nn.Sequential(
            nn.Conv2d(w0, w1, 3, stride=2, padding=1, bias=False), ResBlock(w1, w1)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(w1, w2, 3, stride=2, padding=1, bias=False), ResBlock(w2, w2)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(w2, w3, 3, stride=2, padding=1, bias=False), ResBlock(w3, w3)
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(w3, w4, 3, stride=2, padding=1, bias=False), ResBlock(w4, w4)
        )
        self.up3 = nn.ConvTranspose2d(w4, w3, kernel_size=2, stride=2)
        self.dec3 = ResBlock(w3 * 2, w3)
        self.up2 = nn.ConvTranspose2d(w3, w2, kernel_size=2, stride=2)
        self.dec2 = ResBlock(w2 * 2, w2)
        self.up1 = nn.ConvTranspose2d(w2, w1, kernel_size=2, stride=2)
        self.dec1 = ResBlock(w1 * 2, w1)
        self.up0 = nn.ConvTranspose2d(w1, w0, kernel_size=2, stride=2)
        self.dec0 = ResBlock(w0 * 2, w0)
        self.head0 = nn.Conv2d(w0, num_classes, kernel_size=1)
        self.head1 = nn.Conv2d(w1, num_classes, kernel_size=1)
        self.head2 = nn.Conv2d(w2, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))
        return self.head0(d0), self.head1(d1), self.head2(d2)


class BottleneckAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, num_layers: int = 2) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.pos_proj = nn.Linear(4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        coords = torch.stack([xx, yy, xx.pow(2), yy.pow(2)], dim=-1).reshape(1, h * w, 4)
        tokens = x.flatten(2).transpose(1, 2) + self.pos_proj(coords)
        return self.encoder(tokens).transpose(1, 2).reshape(b, c, h, w)


class GlobalLobuleUNet(nn.Module):
    """6-stage Residual U-Net with global bottleneck self-attention + vermis/hemisphere head."""

    def __init__(
        self,
        in_ch: int = 9,
        num_classes: int = NUM_LOB_CLASSES,
        widths: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
    ) -> None:
        super().__init__()
        w0, w1, w2, w3, w4, w5 = widths
        self.enc0 = ResBlock(in_ch, w0)
        self.enc1 = nn.Sequential(
            nn.Conv2d(w0, w1, 3, stride=2, padding=1, bias=False), ResBlock(w1, w1)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(w1, w2, 3, stride=2, padding=1, bias=False), ResBlock(w2, w2)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(w2, w3, 3, stride=2, padding=1, bias=False), ResBlock(w3, w3)
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(w3, w4, 3, stride=2, padding=1, bias=False), ResBlock(w4, w4)
        )
        self.enc5 = nn.Sequential(
            nn.Conv2d(w4, w5, 3, stride=2, padding=1, bias=False), ResBlock(w5, w5)
        )
        self.attn = BottleneckAttention(w5, num_heads=8, num_layers=2)
        self.regime_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(w5, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.up4 = nn.ConvTranspose2d(w5, w4, 2, stride=2)
        self.dec4 = ResBlock(w4 * 2, w4)
        self.up3 = nn.ConvTranspose2d(w4, w3, 2, stride=2)
        self.dec3 = ResBlock(w3 * 2, w3)
        self.up2 = nn.ConvTranspose2d(w3, w2, 2, stride=2)
        self.dec2 = ResBlock(w2 * 2, w2)
        self.up1 = nn.ConvTranspose2d(w2, w1, 2, stride=2)
        self.dec1 = ResBlock(w1 * 2, w1)
        self.up0 = nn.ConvTranspose2d(w1, w0, 2, stride=2)
        self.dec0 = ResBlock(w0 * 2, w0)
        self.head0 = nn.Conv2d(w0, num_classes, 1)
        self.head1 = nn.Conv2d(w1, num_classes, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.attn(self.enc5(e4))
        regime_logit = self.regime_head(e5).squeeze(-1)
        d4 = self.dec4(torch.cat([self.up4(e5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))
        return self.head0(d0), self.head1(d1), regime_logit


@torch.no_grad()
def predict_full_image(
    model: nn.Module,
    img_2ch: np.ndarray,
    device: torch.device,
    *,
    use_cb: bool = True,
    tta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    _, h, w = img_2ch.shape
    arr = img_2ch.copy()
    has_cb = 1.0 if use_cb else 0.0
    if not use_cb:
        arr[1] = 0.0
    flag = np.full((1, h, w), has_cb, dtype=np.float32)
    x = np.concatenate([arr, flag], axis=0)
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    flips: list[tuple[int, ...]] = [(), (3,), (2,), (2, 3)] if tta else [()]
    probs_sum = torch.zeros((1, NUM_LAYER_CLASSES, h, w), device=device, dtype=torch.float32)
    amp_dt = _amp_dtype(device)
    for dims in flips:
        inp = torch.flip(t, dims=dims) if dims else t
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
            logits = model(inp)[0]
        p = F.softmax(logits.float(), dim=1)
        if dims:
            p = torch.flip(p, dims=dims)
        probs_sum += p[:, :, :h, :w]
    probs = (probs_sum / len(flips)).squeeze(0).cpu().numpy()
    pred = np.argmax(probs, axis=0).astype(np.uint8)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-7, 1.0)), axis=0) / math.log(NUM_LAYER_CLASSES)
    return pred, ent.astype(np.float32)


@torch.no_grad()
def predict_stage1_probs(
    layer_model: nn.Module,
    img_2ch: np.ndarray,
    device: torch.device,
    *,
    use_cb: bool,
) -> np.ndarray:
    _, h, w = img_2ch.shape
    arr = img_2ch.copy()
    has_cb = 1.0 if use_cb else 0.0
    if not use_cb:
        arr[1] = 0.0
    flag = np.full((1, h, w), has_cb, dtype=np.float32)
    x = np.concatenate([arr, flag], axis=0)
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.amp.autocast("cuda", dtype=_amp_dtype(device), enabled=device.type == "cuda"):
        logits = layer_model(t)[0]
    return F.softmax(logits.float(), dim=1)[0, :, :h, :w].cpu().numpy().astype(np.float32)


@torch.no_grad()
def predict_lobules(
    model: nn.Module,
    img_small: np.ndarray,
    probs_small: np.ndarray,
    device: torch.device,
    *,
    use_cb: bool,
    tta: bool = True,
) -> tuple[np.ndarray, float]:
    _, h, w = img_small.shape
    arr = img_small.copy()
    has_cb = 1.0 if use_cb else 0.0
    if not use_cb:
        arr[1] = 0.0
    flag = np.full((1, h, w), has_cb, dtype=np.float32)
    x = np.concatenate([arr, flag, probs_small], axis=0)
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    flips: list[tuple[int, ...]] = [(), (3,), (2,), (2, 3)] if tta else [()]
    p_sum = torch.zeros((1, NUM_LOB_CLASSES, h, w), device=device, dtype=torch.float32)
    reg_sum = 0.0
    amp_dt = _amp_dtype(device)
    for dims in flips:
        inp = torch.flip(t, dims=dims) if dims else t
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
            logits, _, reg_logit = model(inp)
        p = F.softmax(logits.float(), dim=1)
        if dims:
            p = torch.flip(p, dims=dims)
        p_sum += p
        reg_sum += float(torch.sigmoid(reg_logit.float()).item())
    return (p_sum / len(flips)).squeeze(0).cpu().numpy(), reg_sum / len(flips)


@torch.no_grad()
def predict_lobules_multiscale(
    model: nn.Module,
    img_full: np.ndarray,
    probs_full: np.ndarray,
    layer_pred_full: np.ndarray,
    out_h: int,
    out_w: int,
    device: torch.device,
    *,
    use_cb: bool,
    tta: bool = True,
) -> tuple[np.ndarray, float]:
    _, h, w = img_full.shape
    tissue = layer_pred_full > 0
    if np.any(tissue):
        ys, xs = np.where(tissue)
        y_min, y_max = float(ys.min()), float(ys.max())
        x_min, x_max = float(xs.min()), float(xs.max())
        cy, cx = 0.5 * (y_min + y_max), 0.5 * (x_min + x_max)
        span_h = (y_max - y_min + 1.0) / max(float(h), 1.0)
        span_w = (x_max - x_min + 1.0) / max(float(w), 1.0)
    else:
        cy, cx, span_h, span_w = h * 0.5, w * 0.5, 1.0, 1.0

    use_scales: tuple[float, ...] = (
        (1.0,) if not tta else ((1.0, 1.15, 1.30) if max(span_h, span_w) < 0.62 else (1.0, 1.15))
    )
    p_sum = np.zeros((NUM_LOB_CLASSES, out_h, out_w), dtype=np.float32)
    w_sum = np.zeros((1, out_h, out_w), dtype=np.float32)
    reg_sum = 0.0
    n_used = 0
    for sc in use_scales:
        if abs(sc - 1.0) < 1e-3:
            img_s = resize_chw(img_full, out_h, out_w)
            p1_s = resize_chw(probs_full, out_h, out_w)
            lp, ph = predict_lobules(model, img_s, p1_s, device, use_cb=use_cb, tta=tta)
            p_sum += lp
            w_sum += 1.0
            reg_sum += ph
            n_used += 1
            continue
        max_safe_sc = 1.0 / max(span_h * 1.10, span_w * 1.10, 1e-3)
        eff_sc = min(sc, max_safe_sc)
        if eff_sc <= 1.04:
            continue
        ch, cw = round(h / eff_sc), round(w / eff_sc)
        y0 = int(np.clip(round(cy - ch * 0.5), 0, h - ch))
        x0 = int(np.clip(round(cx - cw * 0.5), 0, w - cw))
        img_crop = resize_chw(img_full[:, y0 : y0 + ch, x0 : x0 + cw], out_h, out_w)
        p1_crop = resize_chw(probs_full[:, y0 : y0 + ch, x0 : x0 + cw], out_h, out_w)
        lp_c, ph_c = predict_lobules(model, img_crop, p1_crop, device, use_cb=use_cb, tta=tta)
        sy0, sy1 = round(y0 * out_h / h), round((y0 + ch) * out_h / h)
        sx0, sx1 = round(x0 * out_w / w), round((x0 + cw) * out_w / w)
        if sy1 > sy0 and sx1 > sx0:
            p_sum[:, sy0:sy1, sx0:sx1] += resize_chw(lp_c, sy1 - sy0, sx1 - sx0)
            w_sum[:, sy0:sy1, sx0:sx1] += 1.0
            reg_sum += ph_c
            n_used += 1
    return p_sum / np.maximum(w_sum, 1.0), reg_sum / max(n_used, 1)


@torch.no_grad()
def predict_axial_heatmaps(
    model: nn.Module,
    img_small: np.ndarray,
    p1_small: np.ndarray,
    p2_small: np.ndarray,
    device: torch.device,
    *,
    use_cb: bool,
    tta: bool = True,
) -> np.ndarray:
    _, h, w = img_small.shape
    arr = img_small.copy()
    has_cb = 1.0 if use_cb else 0.0
    if not use_cb:
        arr[1] = 0.0
    flag = np.full((1, h, w), has_cb, dtype=np.float32)
    x = np.concatenate([arr, flag, p1_small, p2_small], axis=0)
    t = torch.from_numpy(x).unsqueeze(0).to(device)
    amp_dt = _amp_dtype(device)
    flips: list[tuple[int, ...]] = [(), (3,), (2,), (2, 3)] if tta else [()]
    acc = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
    for dims in flips:
        inp = torch.flip(t, dims=dims) if dims else t
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
            out = model(inp)[0]
        p = torch.sigmoid(out.float())
        if dims:
            p = torch.flip(p, dims=dims)
        acc += p
    return (acc / len(flips)).squeeze(0).cpu().numpy().astype(np.float32)


def decode_regime_lobule_map(
    lob_probs_small: np.ndarray,
    p_hemi: float,
    out_h: int,
    out_w: int,
    layer_pred_full: np.ndarray,
    *,
    clean_islands: bool = True,
    clean_spills: bool = True,
    auto_fuse_anterior: bool = True,
    work_um_per_px: float = 2.84,
) -> tuple[np.ndarray, str, np.ndarray]:
    pred_regime = "hemisphere" if p_hemi >= 0.5 else "vermis"
    active_ids = HEMI_IDS if pred_regime == "hemisphere" else VERMIS_IDS
    up = np.empty((len(active_ids), out_h, out_w), dtype=np.float32)
    for k, cid in enumerate(active_ids):
        up[k] = cv2.resize(lob_probs_small[cid], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    denom = np.clip(up.sum(axis=0, keepdims=True), 1e-6, None)
    up_norm = up / denom
    lob_pred = np.array(active_ids, dtype=np.uint8)[np.argmax(up_norm, axis=0)]
    cortex_mask = (layer_pred_full >= 1) & (layer_pred_full <= 4)
    lob_pred = np.where(cortex_mask, lob_pred, np.uint8(0))
    if clean_islands and clean_spills:
        lob_pred = clean_tip_spills(
            lob_pred, layer_pred_full, active_ids, work_um_per_px=work_um_per_px
        )
    elif clean_islands:
        lob_pred = remove_disconnected_islands(lob_pred, active_ids, max_rel_size=1.0)
    if auto_fuse_anterior and pred_regime == "vermis":
        lob_pred, _, _ = merge_fused_anterior_lobules(
            lob_pred,
            layer_pred_full,
            id_12=CANON_TO_ID["I/II"],
            id_3=CANON_TO_ID["III"],
            id_123=OUTPUT_I_II_III_ID,
            work_um_per_px=work_um_per_px,
        )
    ent = -np.sum(up_norm * np.log(np.clip(up_norm, 1e-7, 1.0)), axis=0) / math.log(len(active_ids))
    return lob_pred, pred_regime, np.where(cortex_mask, ent, 0.0).astype(np.float32)
