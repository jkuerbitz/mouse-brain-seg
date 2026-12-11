"""Filling the empty middle of a ventricle the classifier only labelled round the rim.

A large open ventricle is a dark, featureless cavity, and its middle looks like the empty
slide around the section. Rules:

1. A pocket of background that is closed in on every side by labelled tissue, that touches
   predicted ventricle, and that is at least `MIN_POCKET_UM` across at its widest, is
   ventricle.
2. Whatever is then surrounded by ventricle on every side is ventricle, whatever the
   classifier called it.

Left alone: pockets touching the image edge or outside background, enclosed tears that touch
no ventricle, and thin dark slits narrower than `MIN_POCKET_UM`. Pockets are 4-connected.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from mouse_brain_seg.wholebrain.labels import LEAF_CLASSES

__all__ = ["MIN_POCKET_UM", "fill_enclosed_ventricle"]

#: A pocket narrower than this at its widest is a slit, not a cavity (see the module docstring).
MIN_POCKET_UM = 100.0

_BACKGROUND = LEAF_CLASSES.index("background")
_VENTRICLE = LEAF_CLASSES.index("ventricle")


def fill_enclosed_ventricle(labels: NDArray[np.integer], um_per_px: float) -> NDArray[np.integer]:
    """Return `labels` with the pockets and patches inside a ventricle made ventricle."""
    out = labels.copy()
    ventricle = labels == _VENTRICLE
    if not ventricle.any():
        return out
    pockets, count = ndi.label(labels == _BACKGROUND)
    if count:
        outside = np.unique(
            np.concatenate([pockets[0], pockets[-1], pockets[:, 0], pockets[:, -1]])
        )
        beside_ventricle = np.unique(pockets[ndi.binary_dilation(ventricle)])
        candidates = np.setdiff1d(beside_ventricle, outside)
        candidates = candidates[candidates != 0]
        if candidates.size:
            # Twice the largest distance to the pocket's edge is the widest circle it holds.
            depth = ndi.distance_transform_edt(np.isin(pockets, candidates))
            widest = 2.0 * um_per_px * np.atleast_1d(ndi.maximum(depth, pockets, candidates))
            ventricle = ventricle | np.isin(pockets, candidates[widest >= MIN_POCKET_UM])
    ventricle = ndi.binary_fill_holes(ventricle)
    out[ventricle] = _VENTRICLE
    return out
