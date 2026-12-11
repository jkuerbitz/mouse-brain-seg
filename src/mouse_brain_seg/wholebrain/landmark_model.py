"""Stage 2 whole-section global landmark U-Net for 10x whole-brain sections.

Sees the entire section at once (~36.3 um/px, shrink=4 from 9.1 um/px) using Stage 1's
predicted region probabilities, low-res DAPI, and the traced outer tissue contour band,
and predicts heat maps for all six anatomical line ends (`wholebrain_seg.lines.ALL_ENDS`):

- `length_cerebellum_end`, `length_bulb_end`
- `height_hippocampus_side_end`, `height_far_side_end`
- `bulb_line_fissure_end`, `bulb_line_edge_end`

Because this network runs *after* Stage 1 on the whole section silhouette, it cannot lose
global context on dim/blurred stains (the cause of caudal-brainstem far-end errors) and
predicts the two bulb-line ends at zero cost to Stage 1's region Dice or brain height.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch import nn

from mouse_brain_seg.wholebrain.labels import LEAF_CLASSES
from mouse_brain_seg.wholebrain.lines import ALL_ENDS, largest_piece

#: Default spatial downsampling factor from Stage 1 working grid (~9.1 um/px -> ~36.3 um/px).
LANDMARK_SHRINK = 4
#: Gaussian width of the outer tissue contour band channel, in um.
CONTOUR_BAND_UM = 120.0
#: Input channels: low-res DAPI (1) + 7 foreground Stage 1 probs + outer tissue contour band (1).
NUM_IN_CHANNELS = 1 + (len(LEAF_CLASSES) - 1) + 1


def _pool_2d(arr: np.ndarray, factor: int) -> np.ndarray:
    h = (arr.shape[-2] // factor) * factor
    w = (arr.shape[-1] // factor) * factor
    if arr.ndim == 2:
        return (
            arr[:h, :w]
            .astype(np.float32)
            .reshape(h // factor, factor, w // factor, factor)
            .mean(axis=(1, 3))
        )
    c = arr.shape[0]
    return (
        arr[:, :h, :w]
        .astype(np.float32)
        .reshape(c, h // factor, factor, w // factor, factor)
        .mean(axis=(2, 4))
    )


def build_landmark_input(
    dapi_norm: np.ndarray,
    stage1_prob: np.ndarray,
    um_per_px: float,
    *,
    shrink: int = LANDMARK_SHRINK,
) -> np.ndarray:
    """Build `(9, H//shrink, W//shrink)` float32 whole-section landmark features.

    Channels:
      0     : pooled normalized DAPI
      1..7  : pooled Stage 1 foreground class probabilities (`LEAF_CLASSES[1:]`)
      8     : outer contour band of `largest_piece(tissue)` (highlights every surface notch)
    """
    dapi_s = _pool_2d(dapi_norm, shrink)[None]  # (1, hs, ws)
    probs_s = _pool_2d(stage1_prob[1:], shrink)  # (7, hs, ws)
    bg_s = _pool_2d(stage1_prob[0], shrink)
    tissue = largest_piece(bg_s < 0.5)
    um_s = um_per_px * shrink
    if tissue.any():
        filled = ndi.binary_fill_holes(tissue)
        dt_in = ndi.distance_transform_edt(filled)
        dt_out = ndi.distance_transform_edt(~filled)
        dist_edge_um = np.minimum(dt_in, dt_out) * um_s
        contour_band = np.exp(-((dist_edge_um / CONTOUR_BAND_UM) ** 2)).astype(np.float32)
    else:
        contour_band = np.zeros_like(dapi_s[0], dtype=np.float32)
    return np.concatenate([dapi_s, probs_s, contour_band[None]], axis=0).astype(np.float32)


class _Res(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm2d(cout, affine=True)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm2d(cout, affine=True)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.leaky_relu(self.n1(self.c1(x)), 0.01)
        y = self.n2(self.c2(y))
        return F.leaky_relu(y + self.skip(x), 0.01)


class WholeBrainLandmarkUNet(nn.Module):
    """Compact 4-stage whole-section residual U-Net for anatomical line-end localization."""

    def __init__(
        self,
        in_channels: int = NUM_IN_CHANNELS,
        num_ends: int = len(ALL_ENDS),
        widths: tuple[int, ...] = (32, 64, 128, 256),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_ends = num_ends
        self.widths = tuple(widths)
        self.stride = 2 ** (len(widths) - 1)
        self.stem = _Res(in_channels, widths[0])
        self.down = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), _Res(b, b))
            for a, b in pairwise(widths)
        )
        self.reduce = nn.ModuleList(nn.Conv2d(b, a, 1, bias=False) for a, b in pairwise(widths))
        self.up = nn.ModuleList(_Res(2 * a, a) for a in widths[:-1])
        self.head = nn.Conv2d(widths[0], num_ends, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [self.stem(x)]
        for d in self.down:
            feats.append(d(feats[-1]))
        y = feats[-1]
        for i in range(len(self.widths) - 2, -1, -1):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.up[i](torch.cat([feats[i], self.reduce[i](y)], dim=1))
        return self.head(y)


def save_landmark_checkpoint(
    path: Path,
    model: WholeBrainLandmarkUNet,
    line_ends: tuple[str, ...] = ALL_ENDS,
    *,
    shrink: int = LANDMARK_SHRINK,
    **extra: Any,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": model.in_channels,
            "widths": list(model.widths),
            "line_ends": list(line_ends),
            "shrink": shrink,
            **extra,
        },
        path,
    )


def load_landmark_checkpoint(
    path: Path, device: torch.device
) -> tuple[WholeBrainLandmarkUNet, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = WholeBrainLandmarkUNet(
        in_channels=int(ckpt["in_channels"]),
        num_ends=len(ckpt["line_ends"]),
        widths=tuple(ckpt["widths"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_landmark_heatmaps(
    model: WholeBrainLandmarkUNet,
    dapi_norm: np.ndarray,
    stage1_prob: np.ndarray,
    um_per_px: float,
    device: torch.device,
    *,
    shrink: int = LANDMARK_SHRINK,
    flip_average: bool = True,
) -> np.ndarray:
    """Predict `(K, H, W)` global landmark heat maps upsampled to the full Stage 1 grid."""
    h_full, w_full = dapi_norm.shape
    feat = build_landmark_input(dapi_norm, stage1_prob, um_per_px, shrink=shrink)
    _, hs, ws = feat.shape
    s = model.stride
    ph, pw = (-hs) % s, (-ws) % s
    x = torch.from_numpy(feat)[None].to(device)
    x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    views = [x, torch.flip(x, dims=[-1])] if flip_average else [x]
    acc = torch.zeros((1, model.num_ends, hs + ph, ws + pw), device=device)
    for i, v in enumerate(views):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(v)
        q = torch.sigmoid(logits.float())
        acc += torch.flip(q, dims=[-1]) if i == 1 else q
    low = (acc / len(views))[:, :, :hs, :ws]
    up = F.interpolate(low, size=(h_full, w_full), mode="bilinear", align_corners=False)[0]
    return up.cpu().numpy().astype(np.float32)


def fuse_landmark_heatmaps(
    local_heat: np.ndarray | None,
    local_ends: tuple[str, ...],
    global_heat: np.ndarray,
    global_ends: tuple[str, ...],
    *,
    um_per_px: float = 9.08,
    global_weight: float = 0.50,
    gate_sigma_um: float = 250.0,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Global-gated fusion of Stage 1 local heat maps and Stage 2 whole-section global heat maps.

    Returns `(heat, ends)` over `global_ends`. For ends predicted by both stages, Stage 1's
    high-resolution local map is multiplied by a smooth spatial prior derived from Stage 2's
    whole-section map (`gate_sigma_um`), so a far-away local hallucination (e.g. on a dim or
    blurred section) is suppressed to ~0 while a concordant high-res local peak sharpens the
    exact corner location. Ends predicted only by Stage 2 (such as `bulb_line_*`) use
    `global_heat` directly.
    """
    if local_heat is None or not local_ends or global_weight >= 1.0:
        return global_heat.astype(np.float32), global_ends
    local_idx = {name: i for i, name in enumerate(local_ends)}
    out = np.empty_like(global_heat, dtype=np.float32)
    w_g = float(global_weight)
    w_l = 1.0 - w_g
    sigma_px = max(1.0, gate_sigma_um / max(um_per_px, 1e-3))
    for k, name in enumerate(global_ends):
        if name in local_idx:
            g = global_heat[k].astype(np.float32)
            gate = ndi.gaussian_filter(g, sigma=sigma_px)
            gmax = float(gate.max())
            gate = gate / gmax if gmax > 1e-6 else np.ones_like(g, dtype=np.float32)
            out[k] = w_g * g + w_l * (local_heat[local_idx[name]].astype(np.float32) * gate)
        else:
            out[k] = global_heat[k]
    return out, global_ends
