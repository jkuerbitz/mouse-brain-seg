"""Closing the forebrain + midbrain outline against the brainstem with a straight line.

The midbrain-brainstem border is closed with a straight segment from the cerebellum end of
the brain length line to the far-side end of the brain height line. Once both ends are placed,
forebrain/midbrain and unoutlined brainstem tissue adjacent to the segment are reassigned to
the appropriate side, disconnected forebrain patches behind the line are cleared, and
unoutlined tissue strictly in front of the line is filled.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from mouse_brain_seg.wholebrain.labels import LEAF_CLASSES

__all__ = [
    "EXTEND_UM",
    "clear_forebrain_behind_line",
    "clear_forebrain_behind_line_ends",
    "drawn_closing_line",
    "fill_forebrain_in_front_of_line",
    "fill_forebrain_in_front_of_line_ends",
    "redraw_straight_border",
    "straighten_closing_line",
    "straighten_from_line_ends",
]

#: How far past a placed end the cut may run on, looking for the edge of the tissue.
EXTEND_UM = 500.0

_FOREBRAIN = LEAF_CLASSES.index("forebrain_midbrain")
_UNOUTLINED = LEAF_CLASSES.index("other_tissue")
#: A drawn border is ruled when 95% of it lies this close to one straight line.
RULED_WITHIN_UM = 25.0
#: Shorter than this is not the closing line.
MIN_DRAWN_UM = 1000.0
#: Drawn masks carry a band of unscored pixels along every outline, so forebrain and
#: unoutlined tissue never touch in one: they are neighbours when this close.
_ACROSS_BAND_UM = 60.0
_CEREBELLUM = LEAF_CLASSES.index("cerebellum")
_BOX = np.ones((3, 3), bool)
#: What a forebrain piece is joined through: the forebrain and what its outline encloses.
_FOREBRAIN_BODY = [
    LEAF_CLASSES.index(n) for n in ("forebrain_midbrain", "ca", "dentate_gyrus", "ventricle")
]


def _inside(body: NDArray[np.bool_], x: float, y: float) -> bool:
    ix, iy = round(x), round(y)
    return 0 <= iy < body.shape[0] and 0 <= ix < body.shape[1] and bool(body[iy, ix])


def straighten_closing_line(
    labels: NDArray[np.integer],
    cerebellum_end: tuple[float, float],
    far_side_end: tuple[float, float],
    forebrain_point: tuple[float, float],
    um_per_px: float,
) -> tuple[NDArray[np.integer], bool]:
    """Return `labels` with the brainstem border redrawn along the segment, and whether it was.

    Points are (x, y) in pixels of `labels`. `forebrain_point` is any point on the forebrain
    side of the line. The second value is False when the section was refused (see the module
    docstring); the labels then come back unchanged.
    """
    return redraw_straight_border(
        labels,
        cerebellum_end,
        far_side_end,
        forebrain_point,
        um_per_px,
        near_class=_FOREBRAIN,
        far_class=_UNOUTLINED,
    )


def redraw_straight_border(
    labels: NDArray[np.integer],
    first_end: tuple[float, float],
    second_end: tuple[float, float],
    near_point: tuple[float, float],
    um_per_px: float,
    *,
    near_class: int,
    far_class: int,
    extend: tuple[bool, bool] = (True, True),
) -> tuple[NDArray[np.integer], bool]:
    """The border between two classes redrawn along a segment: the rule the module describes.

    `near_class` is the class that belongs on `near_point`'s side of the segment, `far_class`
    the one that belongs on the other. `extend` says, for each end in turn, whether the
    segment is carried on past it to the edge of the two classes. Only those two classes
    change, and only where they lie alongside the segment and are joined to it.
    """
    out = labels.copy()
    a, b = np.asarray(first_end, float), np.asarray(second_end, float)
    length = float(np.hypot(*(b - a)))
    if length < 1.0:
        return out, False
    u = (b - a) / length
    body = np.isin(labels, [near_class, far_class])

    def cross(
        x: NDArray[np.floating] | float, y: NDArray[np.floating] | float
    ) -> NDArray[np.floating]:
        return np.asarray(u[0] * (y - a[1]) - u[1] * (x - a[0]))

    offset = float(cross(near_point[0], near_point[1]))
    if abs(offset) < 1.0:  # a point on the line says nothing about which side is which
        return out, False
    near_sign = float(np.sign(offset))

    # Carry each end on until it leaves the two classes.
    reach = max(1, round(EXTEND_UM / um_per_px))
    start, stop = 0.0, length
    for step in range(1, reach + 1 if extend[0] else 1):
        if not _inside(body, *(a - step * u)):
            break
        start = -float(step)
    for step in range(1, reach + 1 if extend[1] else 1):
        if not _inside(body, *(b + step * u)):
            break
        stop = length + step

    # Densely sampled, so the cut is an unbroken chain of pixels (touching at least corner to
    # corner), which tissue followed edge to edge cannot cross.
    t = np.arange(start - 1.0, stop + 1.0 + 0.25, 0.25)
    cx = np.round(a[0] + t * u[0]).astype(int)
    cy = np.round(a[1] + t * u[1]).astype(int)
    ok = (cx >= 0) & (cx < labels.shape[1]) & (cy >= 0) & (cy < labels.shape[0])
    cut = np.zeros(labels.shape, dtype=bool)
    cut[cy[ok], cx[ok]] = True

    ys, xs = np.mgrid[: labels.shape[0], : labels.shape[1]]
    on_near_side = np.sign(cross(xs, ys)) * near_sign > 0
    along = (xs - a[0]) * u[0] + (ys - a[1]) * u[1]
    alongside = (along >= start - 0.5) & (along <= stop + 0.5) & ~cut
    beside = ndi.binary_dilation(cut, structure=np.ones((3, 3), bool)) & ~cut

    for wrong, right, side in (
        (near_class, far_class, ~on_near_side),
        (far_class, near_class, on_near_side),
    ):
        patches, _ = ndi.label((labels == wrong) & side & alongside)
        joined = np.setdiff1d(np.unique(patches[beside]), [0])
        out[np.isin(patches, joined)] = right
    on_cut = cut & body
    out[on_cut & on_near_side] = near_class
    out[on_cut & ~on_near_side] = far_class
    return out, True


def clear_forebrain_behind_line(
    labels: NDArray[np.integer],
    cerebellum_end: tuple[float, float],
    far_side_end: tuple[float, float],
    forebrain_point: tuple[float, float],
) -> NDArray[np.integer]:
    """`labels` with forebrain that is cut off behind the closing line made unoutlined tissue.

    The main forebrain is the largest connected piece (edge to edge, not corner to corner) of
    forebrain together with hippocampus and ventricle. Forebrain outside it changes when more
    than half of the piece is on the other side of the line from `forebrain_point`, and only
    on the piece of tissue the main forebrain belongs to: other sections share the frame, and
    theirs is not behind this line in any sense that matters. Nothing changes when the line
    has no length or the point lies on it.
    """
    out = labels.copy()
    a, b = np.asarray(cerebellum_end, float), np.asarray(far_side_end, float)
    length = float(np.hypot(*(b - a)))
    if length < 1.0:
        return out
    u = (b - a) / length
    offset = u[0] * (forebrain_point[1] - a[1]) - u[1] * (forebrain_point[0] - a[0])
    if abs(offset) < 1.0:
        return out
    pieces, n = ndi.label(np.isin(labels, _FOREBRAIN_BODY))
    if n < 2:
        return out
    main = 1 + int(np.argmax(ndi.sum(np.ones(labels.shape), pieces, range(1, n + 1))))
    ys, xs = np.mgrid[: labels.shape[0], : labels.shape[1]]
    behind = np.sign(u[0] * (ys - a[1]) - u[1] * (xs - a[0])) * np.sign(offset) < 0
    # Only the section being measured: the piece of tissue the main forebrain is part of.
    tissue, _ = ndi.label(labels > 0)
    here = tissue == tissue[pieces == main][0]
    loose = (labels == _FOREBRAIN) & (pieces != main) & here
    index = range(1, n + 1)
    size = np.asarray(ndi.sum(loose, pieces, index))
    size_behind = np.asarray(ndi.sum(loose & behind, pieces, index))
    wrong = [k for k, s, sb in zip(index, size, size_behind, strict=True) if s > 0 and sb > s / 2]
    out[loose & np.isin(pieces, wrong)] = _UNOUTLINED
    return out


def drawn_closing_line(
    mask: NDArray[np.integer], um_per_px: float
) -> dict[str, tuple[float, float]] | None:
    """The two ends of the closing line, read off a drawn mask: (x, y) pixel indices.

    Extracts the longest unbroken run of the border between forebrain + midbrain and
    unoutlined tissue; its ends are the extremes along its long axis, with the end nearer
    the cerebellum labelled `length_cerebellum_end` and the ventral edge notch labelled
    `height_far_side_end`.

    Returns None when there is no such border, no cerebellum, the run is shorter than
    `MIN_DRAWN_UM`, or it is not straight within `RULED_WITHIN_UM`.
    """
    mask = np.asarray(mask)
    forebrain = mask == _FOREBRAIN
    cerebellum = mask == _CEREBELLUM
    if not forebrain.any() or not cerebellum.any():
        return None
    reach = max(1, round(_ACROSS_BAND_UM / um_per_px))
    edge = forebrain & ~ndi.binary_erosion(forebrain, structure=_BOX)
    edge &= ndi.binary_dilation(mask == _UNOUTLINED, structure=_BOX, iterations=reach)
    runs, n = ndi.label(ndi.binary_dilation(edge, structure=_BOX, iterations=2))
    if n == 0:
        return None
    edge &= runs == 1 + int(np.argmax(ndi.sum(edge, runs, range(1, n + 1))))
    ys, xs = np.nonzero(edge)
    pts = np.stack([xs, ys], axis=1).astype(float)
    if len(pts) < 3:
        return None
    mid = pts.mean(axis=0)
    _, _, axes = np.linalg.svd(pts - mid, full_matrices=False)
    along, off = (pts - mid) @ axes[0], np.abs((pts - mid) @ axes[1])
    if (along.max() - along.min()) * um_per_px < MIN_DRAWN_UM:
        return None
    if float(np.percentile(off, 95)) * um_per_px > RULED_WITHIN_UM:
        return None
    first, second = mid + along.min() * axes[0], mid + along.max() * axes[0]
    to_cerebellum = ndi.distance_transform_edt(~cerebellum)
    d1, d2 = (float(to_cerebellum[round(p[1]), round(p[0])]) for p in (first, second))
    if d1 == d2:
        return None
    near, far = (first, second) if d1 < d2 else (second, first)
    return {
        "length_cerebellum_end": (float(near[0]), float(near[1])),
        "height_far_side_end": (float(far[0]), float(far[1])),
    }


def fill_forebrain_in_front_of_line(
    labels: NDArray[np.integer],
    cerebellum_end: tuple[float, float],
    far_side_end: tuple[float, float],
    forebrain_point: tuple[float, float],
) -> NDArray[np.integer]:
    """`labels` with unoutlined tissue in front of the closing line made forebrain + midbrain.

    In front: on `forebrain_point`'s side of the line through the two ends, carried on both
    ways without limit. Only on the piece of tissue the largest forebrain piece belongs to
    (other sections share the frame). Nothing changes when the line has no length, the point
    lies on it, or there is no forebrain.
    """
    out = labels.copy()
    a, b = np.asarray(cerebellum_end, float), np.asarray(far_side_end, float)
    length = float(np.hypot(*(b - a)))
    if length < 1.0:
        return out
    u = (b - a) / length
    offset = u[0] * (forebrain_point[1] - a[1]) - u[1] * (forebrain_point[0] - a[0])
    if abs(offset) < 1.0:
        return out
    pieces, n = ndi.label(np.isin(labels, _FOREBRAIN_BODY))
    if n == 0:
        return out
    main = 1 + int(np.argmax(ndi.sum(np.ones(labels.shape), pieces, range(1, n + 1))))
    tissue, _ = ndi.label(labels > 0)
    here = tissue == tissue[pieces == main][0]
    ys, xs = np.mgrid[: labels.shape[0], : labels.shape[1]]
    in_front = np.sign(u[0] * (ys - a[1]) - u[1] * (xs - a[0])) * np.sign(offset) > 0
    out[(labels == _UNOUTLINED) & in_front & here] = _FOREBRAIN
    return out


def _three_ends(
    ends: dict[str, tuple[float, float, float]],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """Cerebellum end, far-side end and forebrain point from `lines.find_line_ends`, if placed."""
    try:
        picked = [
            ends[n]
            for n in ("length_cerebellum_end", "height_far_side_end", "height_hippocampus_side_end")
        ]
    except KeyError:
        return None
    if min(p[2] for p in picked) <= 0.0:
        return None
    cerebellum, far, top = ((p[0], p[1]) for p in picked)
    return cerebellum, far, top


def clear_forebrain_behind_line_ends(
    labels: NDArray[np.integer], ends: dict[str, tuple[float, float, float]]
) -> NDArray[np.integer]:
    """`clear_forebrain_behind_line` from what `lines.find_line_ends` returned.

    Unchanged when any of the three ends was not placed: there is then no line to be behind.
    """
    three = _three_ends(ends)
    return labels.copy() if three is None else clear_forebrain_behind_line(labels, *three)


def fill_forebrain_in_front_of_line_ends(
    labels: NDArray[np.integer], ends: dict[str, tuple[float, float, float]]
) -> NDArray[np.integer]:
    """`fill_forebrain_in_front_of_line` from what `lines.find_line_ends` returned.

    Unchanged when any of the three ends was not placed.
    """
    three = _three_ends(ends)
    return labels.copy() if three is None else fill_forebrain_in_front_of_line(labels, *three)


def straighten_from_line_ends(
    labels: NDArray[np.integer],
    ends: dict[str, tuple[float, float, float]],
    um_per_px: float,
) -> tuple[NDArray[np.integer], bool]:
    """`straighten_closing_line` from what `lines.find_line_ends` returned.

    The one place the three ends are picked out, so scoring and prediction cannot pick
    differently. Refused (labels unchanged, False) when any of the three was not placed.
    """
    three = _three_ends(ends)
    if three is None:
        return labels.copy(), False
    return straighten_closing_line(labels, *three, um_per_px)
