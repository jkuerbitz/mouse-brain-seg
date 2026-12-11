"""Flecks of a region label in the wrong place take the label of what surrounds them.

The classifier labels pixel by pixel and can leave small stray pieces outside the main region.

The rule: a connected piece of any class but background and ventricle that is smaller than
`MIN_PIECE_UM2`, and is not the largest piece of its class, takes the label it touches most
along its edge (flecks beside it not counted). On the empty slide that is background.

Measured on the 17 validation sections of the full-resolution run, pieces other than the
largest of their class, by whether the annotator drew that class there
(`probes/extra_pieces_probe.py` in that run):

- every class but ventricle: 354 such pieces under 20,000 um2, 0.38 mm2 in all, drawn as
  that class over 2% of their area. These are what the rule removes.
- ventricle: 61 pieces under 20,000 um2, drawn as ventricle over 51% of their area, and
  larger ones over 72-77%. A ventricle really is several pieces, so ventricle is left alone.

`MIN_PIECE_UM2` is the 20,000 um2 `predict.py` already used when writing outlines, not a value
fitted here. Wrong pieces larger than that exist and are kept: 11 from 20,000 to 100,000 um2
(0.45 mm2 in all), none of them drawn as that class. On a torn section a region can really
be in two pieces, so size alone does not condemn them. The nine largest (28 mm2) are the
neighbouring section showing at the edge of the frame, which `predict.py` drops by keeping
the largest piece of tissue and which is not this rule's business.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from mouse_brain_seg.wholebrain.labels import LEAF_CLASSES

__all__ = ["MIN_PIECE_UM2", "absorb_small_pieces"]

#: A piece smaller than this that is not the largest of its class is a fleck.
MIN_PIECE_UM2 = 20_000.0

_KEPT = (LEAF_CLASSES.index("background"), LEAF_CLASSES.index("ventricle"))


def absorb_small_pieces(labels: NDArray[np.integer], um_per_px: float) -> NDArray[np.integer]:
    """Return `labels` with every fleck relabelled to what it touches most."""
    min_px = MIN_PIECE_UM2 / (um_per_px * um_per_px)
    fleck_of = np.zeros(labels.shape, dtype=np.int32)
    count = 0
    for cls in range(len(LEAF_CLASSES)):
        if cls in _KEPT:
            continue
        pieces, n = ndi.label(labels == cls)
        if n < 2:
            continue
        sizes = np.asarray(ndi.sum(np.ones(labels.shape), pieces, np.arange(1, n + 1)))
        small = np.flatnonzero(sizes < min_px) + 1
        small = small[small != int(np.argmax(sizes)) + 1]
        for piece in small:
            count += 1
            fleck_of[pieces == piece] = count
    out = labels.copy()
    if count == 0:
        return out
    cross = ndi.generate_binary_structure(2, 1)
    for k, where in enumerate(ndi.find_objects(fleck_of), start=1):
        if where is None:
            continue
        grown = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(where, labels.shape, strict=True)
        )
        mine = fleck_of[grown] == k
        rim = ndi.binary_dilation(mine, structure=cross) & (fleck_of[grown] == 0)
        around = labels[grown][rim]
        if around.size:
            out[grown][mine] = np.bincount(around).argmax()
    return out
