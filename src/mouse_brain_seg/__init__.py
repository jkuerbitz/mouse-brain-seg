"""Mouse sagittal brain & cerebellum segmentation exporting editable ImageJ ROIs."""

from __future__ import annotations

import torch

__version__ = "0.1.0"
__all__ = ["__version__", "select_device"]


def select_device(requested: str = "auto") -> torch.device:
    """Choose the best available PyTorch device (`cuda` -> `mps` -> `cpu`) unless specified."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
