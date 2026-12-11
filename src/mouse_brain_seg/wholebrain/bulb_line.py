"""The straight part of the border between the olfactory bulb and the forebrain.

A clear fissure separates part of the forebrain from the bulb, followed by a straight segment
running to the edge of the tissue. `straighten_bulb_line` redraws a predicted border along the
segment between the fissure end and the edge end.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon, find_contours

from mouse_brain_seg.wholebrain.closing_line import redraw_straight_border
from mouse_brain_seg.wholebrain.labels import LEAF_CLASSES
from mouse_brain_seg.wholebrain.lines import BULB_LINE_ENDS, largest_piece

__all__ = [
    "BULB_LINE_ENDS",
    "MIN_RULED_UM",
    "RULED_WITHIN_UM",
    "drawn_bulb_line",
    "straighten_bulb_line",
]

#: A stretch of border counts as ruled when it stays this close to a straight line.
RULED_WITHIN_UM = 20.0
#: A ruled stretch shorter than this is not the line the annotators rule.
MIN_RULED_UM = 500.0
#: The edge end is where the border ends: this close, along the border, to its last point.
_EDGE_WITHIN_UM = 150.0
#: A fissure narrower than twice this is closed before asking which end is deep in the tissue.
_CLOSE_FISSURE_UM = 250.0
#: The fissure end must be this much deeper in the section than the edge end to be named.
_MIN_DEEPER_UM = 100.0

_BULB = LEAF_CLASSES.index("olfactory_bulb")
_FOREBRAIN = LEAF_CLASSES.index("forebrain_midbrain")


def drawn_bulb_line(
    mask: NDArray[np.integer], um_per_px: float
) -> dict[str, tuple[float, float]] | None:
    """The two ends of the ruled stretch as `{name: (x, y)}` in pixel-index units, or None.

    None when the section has no bulb touching forebrain + midbrain, when the border has no
    ruled stretch of `MIN_RULED_UM`, or when that stretch does not reach an end of the border
    (so neither of its ends can be called the edge end). A section that returns None says
    nothing about this line rather than something wrong.
    """
    bulb = mask == _BULB
    forebrain = mask == _FOREBRAIN
    if not bulb.any() or not forebrain.any():
        return None
    bulb = largest_piece(bulb)
    near = ndi.distance_transform_edt(~forebrain) <= 2.0
    contours = find_contours(np.pad(bulb, 1).astype(np.float32), 0.5)  # type: ignore[no-untyped-call]
    ring = max(contours, key=len)[:-1] - 1.0  # (row, col), open
    rows = np.clip(ring[:, 0].round().astype(int), 0, mask.shape[0] - 1)
    cols = np.clip(ring[:, 1].round().astype(int), 0, mask.shape[1] - 1)
    on = near[rows, cols]
    if on.sum() < 10 or on.all():
        return None
    first_off = int(np.argmin(on))  # start the ring off the border, so no run wraps round
    ring, on = np.roll(ring, -first_off, axis=0), np.roll(on, -first_off)
    best, start = (0, 0), None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    border = ring[best[0] : best[1]]
    if len(border) < 3:
        return None
    poly = approximate_polygon(border, RULED_WITHIN_UM / um_per_px)  # type: ignore[no-untyped-call]
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1) * um_per_px
    k = int(np.argmax(seg))
    if seg[k] < MIN_RULED_UM:
        return None
    before, after = float(seg[:k].sum()), float(seg[k + 1 :].sum())
    if min(before, after) > _EDGE_WITHIN_UM:
        return None
    # Which end is which. Where the fissure gapes, the bulb stops touching the forebrain at
    # the corner, so both ends of the ruled stretch are ends of the border. The edge end is
    # on the outside of the section; the fissure end is deep in it once the fissure is closed.
    reach = _CLOSE_FISSURE_UM / um_per_px
    tissue = np.pad(mask > 0, int(np.ceil(reach)) + 1)
    grown = ndi.distance_transform_edt(~tissue) <= reach
    closed = ndi.distance_transform_edt(grown) > reach
    depth = ndi.distance_transform_edt(ndi.binary_fill_holes(closed)) * um_per_px
    pad = int(np.ceil(reach)) + 1

    def deep(p: NDArray[np.float64]) -> float:
        r = int(np.clip(round(p[0]) + pad, 0, depth.shape[0] - 1))
        c = int(np.clip(round(p[1]) + pad, 0, depth.shape[1] - 1))
        return float(depth[r, c])

    d0, d1 = deep(poly[k]), deep(poly[k + 1])
    if abs(d0 - d1) < _MIN_DEEPER_UM:
        return None
    edge, fissure = (poly[k], poly[k + 1]) if d0 < d1 else (poly[k + 1], poly[k])
    return {
        "bulb_line_fissure_end": (float(fissure[1]), float(fissure[0])),
        "bulb_line_edge_end": (float(edge[1]), float(edge[0])),
    }


def straighten_bulb_line(
    labels: NDArray[np.integer],
    ends: dict[str, tuple[float, float, float]],
    um_per_px: float,
) -> tuple[NDArray[np.integer], bool]:
    """Redraw the bulb's border along the segment between the two placed ends.

    `ends` is what `lines.find_line_ends` returned. Refused (labels unchanged, False) when
    either end was not placed, there is no bulb, or the bulb's centre lies on the line. Which
    side is the bulb's is taken from the centre of its largest piece, so a mirrored section
    gives the mirrored answer. Only olfactory bulb and forebrain + midbrain change.
    """
    try:
        fissure, edge = ends["bulb_line_fissure_end"], ends["bulb_line_edge_end"]
    except KeyError:
        return labels.copy(), False
    bulb = labels == _BULB
    if min(fissure[2], edge[2]) <= 0.0 or not bulb.any():
        return labels.copy(), False
    ys, xs = np.nonzero(largest_piece(bulb))
    return redraw_straight_border(
        labels,
        fissure[:2],
        edge[:2],
        (float(xs.mean()), float(ys.mean())),
        um_per_px,
        near_class=_BULB,
        far_class=_FOREBRAIN,
        extend=(False, True),
    )
