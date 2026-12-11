"""The whole-brain region network and the input normalization it was trained with.

Self-contained on purpose: this file imports nothing from the cerebellum pipeline, so either
model can be changed, retrained or deleted without touching the other. The architecture is the
same family (a 2D residual U-Net), written out again here rather than shared.

A checkpoint written by `save_checkpoint` carries everything needed to rebuild the network and
feed it correctly: widths, class names, the working resolution and the normalization name.

The network can also carry a **line-end head**: one heat map per named end of the two
measurement lines (`wholebrain_seg.lines.LINE_ENDS`), read off the same features as the regions.
A checkpoint without `line_ends` is a regions-only network and loads as one.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NORMALIZATION = "log1p-percentile-1-99.8"


def normalize_dapi(plane: np.ndarray) -> np.ndarray:
    """Per-section DAPI normalization to roughly 0..1: log intensity between two percentiles."""
    x = np.log1p(plane.astype(np.float32))
    lo, hi = (float(v) for v in np.percentile(x, (1.0, 99.8)))
    return np.clip((x - lo) / max(hi - lo, 1e-3), 0.0, 1.2).astype(np.float32)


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


class WholeBrainUNet(nn.Module):
    """Residual U-Net: one input plane (DAPI), one logit map per leaf class.

    `len(widths)` stages; the input's height and width must be multiples of `self.stride`.
    With `num_line_ends > 0` it also returns one heat-map logit per line end.
    """

    def __init__(
        self,
        num_classes: int,
        widths: tuple[int, ...] = (32, 64, 128, 256, 384),
        num_line_ends: int = 0,
    ) -> None:
        super().__init__()
        self.widths = tuple(widths)
        self.num_classes = num_classes
        self.num_line_ends = num_line_ends
        self.stride = 2 ** (len(widths) - 1)
        self.stem = _Res(1, widths[0])
        self.down = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), _Res(b, b))
            for a, b in pairwise(widths)
        )
        self.reduce = nn.ModuleList(nn.Conv2d(b, a, 1, bias=False) for a, b in pairwise(widths))
        self.up = nn.ModuleList(_Res(2 * a, a) for a in widths[:-1])
        self.head = nn.Conv2d(widths[0], num_classes, 1)
        # A coarse second head, used only as an auxiliary loss during training.
        self.aux = nn.Conv2d(widths[1], num_classes, 1) if len(widths) > 1 else None
        self.line_head: nn.Module | None = None
        if num_line_ends > 0:
            last = nn.Conv2d(widths[0], num_line_ends, 1)
            nn.init.constant_(
                last.bias, -4.0
            )  # start from "no end here", which is almost everywhere
            self.line_head = nn.Sequential(_Res(widths[0], widths[0]), last)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        feats = [self.stem(x)]
        for d in self.down:
            feats.append(d(feats[-1]))
        y = feats[-1]
        aux: torch.Tensor | None = None
        for i in range(len(self.widths) - 2, -1, -1):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.up[i](torch.cat([feats[i], self.reduce[i](y)], dim=1))
            if i == 1 and self.aux is not None:
                aux = self.aux(y)
        lines = self.line_head(y) if self.line_head is not None else None
        return self.head(y), aux, lines


def save_checkpoint(
    path: Path,
    model: WholeBrainUNet,
    classes: tuple[str, ...],
    line_ends: tuple[str, ...] = (),
    **extra: Any,
) -> None:
    if len(line_ends) != model.num_line_ends:
        raise ValueError("line end names do not match the network's line-end head")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "widths": list(model.widths),
            "classes": list(classes),
            "line_ends": list(line_ends),
            "normalization": NORMALIZATION,
            **extra,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[WholeBrainUNet, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["normalization"] != NORMALIZATION:
        raise ValueError(f"checkpoint expects normalization {ckpt['normalization']!r}")
    ckpt.setdefault("line_ends", [])  # checkpoints from before the line-end head
    model = WholeBrainUNet(len(ckpt["classes"]), tuple(ckpt["widths"]), len(ckpt["line_ends"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_maps(
    model: WholeBrainUNet, image: np.ndarray, device: torch.device, *, flip_average: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """One normalized plane, whole frame at once: class probabilities `(C, H, W)` and, when the
    network has a line-end head, one heat map per line end `(K, H, W)` in 0..1.

    Averaging over a mirrored copy is sound for the heat maps too: the ends are named by what
    they are next to, so a mirrored section has the same named ends at mirrored places.
    """
    h, w = image.shape
    s = model.stride
    ph, pw = (-h) % s, (-w) % s
    x = torch.from_numpy(image)[None, None].to(device)
    x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    views = [x, torch.flip(x, dims=[-1])] if flip_average else [x]
    total = torch.zeros((model.num_classes, h + ph, w + pw), device=device)
    heat = torch.zeros((model.num_line_ends, h + ph, w + pw), device=device)
    for i, v in enumerate(views):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, _, lines = model(v)
        p = torch.softmax(logits.float(), dim=1)[0]
        total += torch.flip(p, dims=[-1]) if i == 1 else p
        if lines is not None:
            q = torch.sigmoid(lines.float())[0]
            heat += torch.flip(q, dims=[-1]) if i == 1 else q
    prob = (total / len(views))[:, :h, :w].cpu().numpy()
    return prob, ((heat / len(views))[:, :h, :w].cpu().numpy() if model.num_line_ends else None)


def predict_probabilities(
    model: WholeBrainUNet, image: np.ndarray, device: torch.device, *, flip_average: bool = True
) -> np.ndarray:
    """Class probabilities `(C, H, W)` only; see `predict_maps`."""
    return predict_maps(model, image, device, flip_average=flip_average)[0]
