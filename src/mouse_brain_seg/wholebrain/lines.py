"""The two measurement lines (brain length, brain height) as four named ends.

A line in an ROI zip is two points in the order the annotator clicked them, on a section that
may be mounted either way round. To learn or score a line end it needs a name that means the
same thing on every section, so the ends are named by what they are next to:

- the length line has a **cerebellum end** (the end nearer the cerebellum) and a **bulb end**;
- the height line crosses the length line, and has an end on the **hippocampus side** of it and
  an end on the **far side**.

Both rules use only distances and sides, so mirroring or rotating the section does not change
which end gets which name. When a rule cannot tell the two ends apart the section is refused
(`LineOrderError`) rather than named by guess.

Anatomical definitions of the two measurement lines:

- **length**: from the top corner where the olfactory bulb joins the cortex (the bulb end) to
  the bottom corner of the cerebellum where it joins the brainstem and midbrain (the
  cerebellum end);
- **height**: across the midbrain, from the corner at the bottom of its junction with the
  brainstem (the far-side end) to the highest point of the curve on top (the hippocampus-side
  end).

Three of the ends are corners. The fourth is the top of a curve, and the drawings do not pin
it more tightly than that: the bright seam the end sits on runs a median 12 degrees off
parallel to the length line at the drawn end (p10 3, p90 32), and neither "farthest from the
bottom corner", "farthest from the length line" nor "topmost in the picture" fits better
(`probes/height_top_end_probe.py` in the export run). Sliding that end 0.5 mm along the seam
changes the height by about 3%, so the height is the thing to score, not the end's position.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from mouse_brain_seg.wholebrain.labels import DERIVED_REGIONS, LEAF_CLASSES

__all__ = [
    "ALL_ENDS",
    "BULB_LINE_ENDS",
    "LINE_ENDS",
    "LINE_OF_END",
    "LineOrderError",
    "find_line_ends",
    "largest_piece",
    "name_line_ends",
    "peak_position",
]

LINE_ENDS: tuple[str, ...] = (
    "length_cerebellum_end",
    "length_bulb_end",
    "height_hippocampus_side_end",
    "height_far_side_end",
)
#: The two ends of the ruled stretch of the bulb's border (`wholebrain_seg.bulb_line`). Not a
#: measurement: the border between olfactory bulb and forebrain is redrawn between them.
BULB_LINE_ENDS: tuple[str, ...] = ("bulb_line_fissure_end", "bulb_line_edge_end")
#: Every end a network can be taught, in heat-map order. A checkpoint records which it has.
ALL_ENDS: tuple[str, ...] = LINE_ENDS + BULB_LINE_ENDS
#: Which line each end belongs to (names from `labels.LINES`, plus the bulb's border).
LINE_OF_END: dict[str, str] = {
    "bulb_line_fissure_end": "bulb_border",
    "bulb_line_edge_end": "bulb_border",
    "length_cerebellum_end": "brain_length",
    "length_bulb_end": "brain_length",
    "height_hippocampus_side_end": "brain_height",
    "height_far_side_end": "brain_height",
}
_ID = {n: i for i, n in enumerate(LEAF_CLASSES)}
#: An end must be this many pixels nearer the cerebellum than the other to be called nearer.
_MIN_NEARER_PX = 3.0
#: How far outside the measured piece of tissue, and how far from the border it is named
#: after, a predicted end may be placed, in um.
END_MARGIN_UM = 150.0
#: The two ends of one line are at least this far apart, in um. The shortest line drawn on the
#: 99 development sections is 2.81 mm (a height line; the shortest length line is 6.62 mm).
MIN_LINE_UM = 1000.0
#: The region a length end is named after. Drawn ends sit on that region's border with
#: forebrain + midbrain: median 12 um for the cerebellum end, 4.5 um for the bulb end.
END_REGION: dict[str, str] = {
    "length_cerebellum_end": "cerebellum",
    "length_bulb_end": "olfactory_bulb",
    "bulb_line_fissure_end": "olfactory_bulb",
    "bulb_line_edge_end": "olfactory_bulb",
}


class LineOrderError(ValueError):
    """The two ends of a line could not be told apart on this section."""


def _distance_to(points_xy: NDArray[np.float64], region: NDArray[np.bool_]) -> NDArray[np.float64]:
    ys, xs = np.nonzero(region)
    centres = np.stack([xs + 0.5, ys + 0.5], axis=1)
    d = np.linalg.norm(centres[None, :, :] - points_xy[:, None, :], axis=2)
    return np.asarray(d.min(axis=1), dtype=np.float64)


def _side(p: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Which side of the line a->b the point is on: the sign of the cross product."""
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def name_line_ends(
    length: NDArray[np.float64], height: NDArray[np.float64], mask: NDArray[np.uint8]
) -> dict[str, tuple[float, float]]:
    """Name the four ends. `length` and `height` are `(2, 2)` x,y in the mask's pixel units."""
    length = np.asarray(length, dtype=np.float64)
    height = np.asarray(height, dtype=np.float64)
    cerebellum = mask == _ID["cerebellum"]
    hippocampus = (mask == _ID["ca"]) | (mask == _ID["dentate_gyrus"])
    if not cerebellum.any():
        raise LineOrderError("no cerebellum on this section to name the length line's ends by")
    if not hippocampus.any():
        raise LineOrderError("no hippocampus on this section to name the height line's ends by")

    d = _distance_to(length, cerebellum)
    if abs(d[0] - d[1]) < _MIN_NEARER_PX:
        raise LineOrderError(
            "neither end of the length line is nearer the cerebellum "
            f"({d[0]:.1f} and {d[1]:.1f} px)"
        )
    near, far = (length[0], length[1]) if d[0] < d[1] else (length[1], length[0])

    ys, xs = np.nonzero(hippocampus)
    centre = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
    s_hip = _side(centre, near, far)
    s0, s1 = _side(height[0], near, far), _side(height[1], near, far)
    if s_hip == 0 or s0 * s1 >= 0:
        raise LineOrderError("the height line does not cross the length line")
    hip_side, far_side = (height[0], height[1]) if s0 * s_hip > 0 else (height[1], height[0])

    def xy(p: NDArray[np.float64]) -> tuple[float, float]:
        return float(p[0]), float(p[1])

    return {
        "length_cerebellum_end": xy(near),
        "length_bulb_end": xy(far),
        "height_hippocampus_side_end": xy(hip_side),
        "height_far_side_end": xy(far_side),
    }


def largest_piece(tissue: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The largest connected piece of a mask: the section being measured.

    A neighbouring section in the frame is tissue too, with a cerebellum and a bulb of its own,
    so both the areas and the line ends are read from one piece only.
    """
    lab, n = ndi.label(tissue)
    if n <= 1:
        return np.asarray(tissue, dtype=bool)
    sizes = np.asarray(ndi.sum_labels(tissue, lab, index=np.arange(1, n + 1)))
    return np.asarray(lab == int(np.argmax(sizes)) + 1)


def peak_position(
    heat: NDArray[np.floating], window: float = 4.0, within: NDArray[np.bool_] | None = None
) -> tuple[float, float, float]:
    """Where a heat map peaks: `(x, y, peak)` in pixel-index units, refined between pixels.

    `within`, when given, is where a peak may be: the map is read as zero everywhere else.

    The refinement is a weighted centre of the map round its maximum, with a Gaussian window of
    `window` pixels that is re-centred on each estimate. A fixed box round the brightest pixel
    is pulled towards that pixel's centre (0.2 px on a 3 px blob); re-centring removes that.
    `peak` is the map's maximum, which a caller reads as how sure the map is; a flat map gives 0.
    """
    heat = np.asarray(heat, dtype=np.float64)
    if within is not None:
        heat = np.where(within, heat, 0.0)
    iy, ix = (int(v) for v in np.unravel_index(int(np.argmax(heat)), heat.shape))
    peak = float(heat[iy, ix])
    if peak <= 0.0:
        return float(ix), float(iy), 0.0
    r = int(np.ceil(3 * window))
    y0, y1 = max(0, iy - r), min(heat.shape[0], iy + r + 1)
    x0, x1 = max(0, ix - r), min(heat.shape[1], ix + r + 1)
    patch = np.clip(heat[y0:y1, x0:x1], 0.0, None)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    x, y = float(ix), float(iy)
    for _ in range(12):
        w = patch * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * window**2))
        total = float(w.sum())
        if total <= 0.0:
            break
        x, y = float((w * xs).sum() / total), float((w * ys).sum() / total)
    return x, y, peak


def find_line_ends(
    heat: NDArray[np.floating],
    labels: NDArray[np.integer],
    um_per_px: float,
    ends: tuple[str, ...] = LINE_ENDS,
) -> dict[str, tuple[float, float, float]]:
    """Read the line ends off the network's heat maps: `{end: (x, y, peak)}`, pixel-index units.

    `heat[k]` is the map for `ends[k]` and `labels` the predicted leaf classes on the same grid.
    This is the one place a heat map becomes a position, so validation scores exactly what
    prediction writes. Geometric constraints keep each predicted end anatomically valid:

    - an end is on the section being measured: on the largest piece of predicted tissue or
      within `END_MARGIN_UM` of it;
    - a length end is where the region it is named after meets forebrain + midbrain: within
      `END_MARGIN_UM` of both. Only the largest piece of that region counts, since a fleck of
      wrongly labelled cerebellum beside the bulb drew the cerebellum end 7 mm away; and a
      strip of forebrain thinner than the margin does not count as forebrain, since the region
      network runs one down the border between cerebellum and unoutlined tissue and the end
      slid 1.6-1.9 mm along it;
    - the two ends of a line are different places. A map often has a second blob on the other
      end of its own line, so the end with the taller peak is placed first and the other is
      kept `MIN_LINE_UM` away from it.

    An end with nowhere to go (its region was not predicted, or nothing is left after the
    other end is placed) comes back with `peak` 0.0; the caller must not measure that line.
    """
    labels = np.asarray(labels)
    margin = max(1, round(END_MARGIN_UM / um_per_px))
    tissue = largest_piece(labels > 0)
    near = ndi.binary_dilation(tissue, iterations=margin)
    forebrain = tissue & np.isin(
        labels, [_ID[n] for n in DERIVED_REGIONS["forebrain_midbrain_as_drawn"]]
    )
    # A strip of forebrain narrower than the margin is not the forebrain: opening removes it.
    body = ndi.binary_opening(forebrain, iterations=margin)
    by_forebrain = ndi.binary_dilation(body, iterations=margin)
    where: dict[str, NDArray[np.bool_]] = {}
    for name in ends:
        region = END_REGION.get(name)
        if region is None:
            where[name] = near
            continue
        piece = largest_piece(tissue & (labels == _ID[region]))
        where[name] = near & by_forebrain & ndi.binary_dilation(piece, iterations=margin)

    index = {name: k for k, name in enumerate(ends)}
    ys, xs = np.mgrid[: labels.shape[0], : labels.shape[1]]
    found: dict[str, tuple[float, float, float]] = {}

    # Place brain_length first so length_cerebellum_end can anchor the canonical brain frame
    # for brain_height (anterior-ventral sector for height_far_side_end, anterior-dorsal for
    # height_hippocampus_side_end). Every reference far-side end sits in [25.5, 52.7] deg,
    # distance [1.5, 3.0] mm from the cerebellum end; hippocampus-side ends sit in
    # [-76, -42] deg, distance [1.5, 2.7] mm.
    line_order = sorted(
        dict.fromkeys(LINE_OF_END[n] for n in ends),
        key=lambda ln: 0 if ln == "brain_length" else 1 if ln == "brain_height" else 2,
    )

    def _apply_height_sectors() -> None:
        ce = found.get("length_cerebellum_end")
        if ce is None or ce[2] <= 0.0:
            return
        cbm = largest_piece(tissue & (labels == _ID["cerebellum"]))
        bs = tissue & (labels == _ID["other_tissue"])
        fb_ref = body if body.any() else forebrain
        if not (cbm.any() and bs.any() and fb_ref.any()):
            return
        cy, cx = np.nonzero(cbm)
        fy, fx = np.nonzero(fb_ref)
        by, bx = np.nonzero(bs)
        c_xy = np.array([float(cx.mean()), float(cy.mean())])
        f_xy = np.array([float(fx.mean()), float(fy.mean())])
        b_xy = np.array([float(bx.mean()), float(by.mean())])
        ap = f_xy - c_xy
        ap_norm = float(np.hypot(ap[0], ap[1]))
        if ap_norm < 1.0:
            return
        e_ap = ap / ap_norm
        e_v = np.array([-e_ap[1], e_ap[0]])
        if float(np.dot(b_xy - c_xy, e_v)) < 0.0:
            e_v = -e_v
        du = ((xs - ce[0]) * e_ap[0] + (ys - ce[1]) * e_ap[1]) * um_per_px
        dv = ((xs - ce[0]) * e_v[0] + (ys - ce[1]) * e_v[1]) * um_per_px
        dist_um = np.hypot(du, dv)
        ang_deg = np.degrees(np.arctan2(dv, du))
        sectors = {
            "height_far_side_end": (
                (ang_deg >= 5.0) & (ang_deg <= 80.0) & (dist_um >= 800.0) & (dist_um <= 4200.0)
            ),
            "height_hippocampus_side_end": (
                (ang_deg >= -85.0) & (ang_deg <= -10.0) & (dist_um >= 800.0) & (dist_um <= 4000.0)
            ),
        }
        for name, sector in sectors.items():
            if name in where:
                narrowed = where[name] & sector
                if narrowed.any():
                    where[name] = narrowed

    for line in line_order:
        if line == "brain_height":
            _apply_height_sectors()
        pair = [n for n in ends if LINE_OF_END[n] == line]
        tallest = {n: float(np.where(where[n], heat[index[n]], 0.0).max()) for n in pair}
        placed: list[tuple[float, float]] = []
        for name in sorted(pair, key=lambda n: -tallest[n]):
            allowed = where[name]
            for px, py in placed:
                allowed = allowed & (np.hypot(xs - px, ys - py) * um_per_px >= MIN_LINE_UM)
            x, y, peak = peak_position(heat[index[name]], within=allowed)
            found[name] = (x, y, peak)
            if peak > 0.0:
                placed.append((x, y))
    return {name: found[name] for name in ends}
