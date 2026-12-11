"""Derive cerebellar morphometrics and editable ImageJ polylines from predicted masks.

Computes all four lab morphometrics directly from `(layer_mask, lobule_mask)` at native
`um_per_px` resolution:

1. **Whole-cerebellum outline & area (`Cerebellum` polygon ROI):**
   Union of cortical layers (`ML`, `PCL`, `GCL`, `WM`) + `DCN`, with deep interior
   arbor-vitae pockets around `DCN` closed (closing `GCL|WM|DCN` only, so external pial
   fissures wrapped in `ML` are never bridged) and interior holes filled.
2. **PCL length per lobule (`PCL Length-Lob <X>`):**
   Geodesic skeleton spine traced along each lobule's `PCL` ribbon from apex to apex.
3. **Lobule axial length (`Length-Lob <X>`):**
   Medial-axis-weighted polyline from each lobule's deep `WM` base (nearest the
   cerebellar core / `DCN`) to its distal outer `ML` pial crown tip (naturally
   simplifies to a straight 2-point segment on straight folia).
4. **Fissure depth (`Fissure Depth-<A>|<B>`):**
   Editable polyline along the shared `ML` cleft midline between adjacent lobules from
   the outer fissure mouth to the deep fissure apex.

Zero GUI/server dependencies.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
)
from scipy.ndimage import (
    label as cc_label,
)
from shapely.geometry import LineString, MultiPolygon, Polygon
from skimage.graph import MCP_Geometric
from skimage.measure import find_contours
from skimage.morphology import disk, skeletonize

__all__ = [
    "HEMISPHERE_FISSURE_PAIRS",
    "VERMIS_FISSURE_PAIRS",
    "LineMetric",
    "MorphometricsResult",
    "WholeCerebellumOutline",
    "extract_morphometrics",
    "polyline_length_px",
]

VERMIS_FISSURE_PAIRS: tuple[tuple[str, str], ...] = (
    ("I/II", "III"),
    ("III", "IV/V"),
    ("I/II/III", "IV/V"),
    ("IV/V", "VI"),
    ("VI", "VII"),
    ("VII", "VIII"),
    ("VIII", "IX"),
    ("IX", "X"),
)

HEMISPHERE_FISSURE_PAIRS: tuple[tuple[str, str], ...] = (
    ("ABL", "ADL"),
    ("ADL", "CEN"),
    ("ABL/ADL", "CEN"),
    ("CEN", "POS"),
    ("POS", "INF"),
    ("CEN", "INF"),
    ("CEN/POS", "INF"),
    ("ABL", "INF"),
    ("ABL/ADL", "INF"),
    ("ADL", "CEN/POS"),
)

_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


@dataclass(frozen=True)
class LineMetric:
    """One derived linear measurement, ready to export as an ImageJ POLYLINE ROI."""

    roi_name: str
    kind: str  # "pcl_length" | "axial_length" | "fissure_curved"
    target: str  # lobule name ("VI") or fissure name ("IV/V|VI")
    points_native: list[tuple[float, float]]  # (x, y) in native pixel coordinates
    length_px: float
    length_um: float


@dataclass(frozen=True)
class WholeCerebellumOutline:
    """Whole-cerebellum polygon (including DCN & enclosed deep arbor vitae core)."""

    polygons_native: list[Polygon]
    area_px2: float
    area_um2: float
    annotated_plus_dcn_area_px2: float
    annotated_plus_dcn_area_um2: float


@dataclass(frozen=True)
class MorphometricsResult:
    """All derived whole-section morphometrics."""

    whole_cerebellum: WholeCerebellumOutline
    pcl_lengths: list[LineMetric] = field(default_factory=list)
    axial_lengths: list[LineMetric] = field(default_factory=list)
    fissure_curved: list[LineMetric] = field(default_factory=list)

    def all_lines(self) -> list[LineMetric]:
        return [
            *self.pcl_lengths,
            *self.axial_lengths,
            *self.fissure_curved,
        ]


def polyline_length_px(pts: Sequence[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def _edt_closing(mask: npt.NDArray[np.bool_], radius: float) -> npt.NDArray[np.bool_]:
    """Exact Euclidean disk closing in O(H*W) time independent of radius via EDT."""
    if radius <= 0 or not np.any(mask):
        return mask
    pad = math.ceil(radius) + 2
    padded = np.pad(mask, pad, mode="constant", constant_values=False)
    dilated: npt.NDArray[np.bool_] = distance_transform_edt(~padded) <= radius
    eroded: npt.NDArray[np.bool_] = distance_transform_edt(dilated) > radius
    return eroded[pad:-pad, pad:-pad]


def _tight_bbox(mask: npt.NDArray[np.bool_], margin: int = 8) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    h, w = mask.shape
    r0 = max(0, int(ys.min()) - margin)
    r1 = min(h, int(ys.max()) + margin + 1)
    c0 = max(0, int(xs.min()) - margin)
    c1 = min(w, int(xs.max()) + margin + 1)
    return r0, r1, c0, c1


def _disk(radius: int) -> npt.NDArray[np.bool_]:
    raw: Any = disk(radius)  # type: ignore[no-untyped-call]
    return np.asarray(raw, dtype=np.bool_)


def _skeletonize(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    raw: Any = skeletonize(mask)  # type: ignore[no-untyped-call]
    return np.asarray(raw, dtype=np.bool_)


def _largest_component(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    labeled, n = cc_label(mask)
    if n <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    out: npt.NDArray[np.bool_] = labeled == best
    return out


def _longest_skeleton_path(skel: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Find the longest geodesic path (tree diameter) in a binary 8-connected skeleton."""
    coords = np.argwhere(skel)
    if len(coords) < 2:
        return [(int(r), int(c)) for r, c in coords]

    node_set: set[tuple[int, int]] = {(int(r), int(c)) for r, c in coords}

    def farthest_from(
        start: tuple[int, int],
    ) -> tuple[tuple[int, int], dict[tuple[int, int], tuple[int, int] | None]]:
        # Weighted BFS / SPFA on tiny 1D skeleton graph (<3k nodes -> <3ms)
        dist: dict[tuple[int, int], float] = {start: 0.0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        q: deque[tuple[int, int]] = deque([start])
        while q:
            r, c = q.popleft()
            d0 = dist[(r, c)]
            for dr, dc, w in _NEIGHBORS_8:
                nb = (r + dr, c + dc)
                if nb in node_set:
                    nd = d0 + w
                    if nd + 1e-9 < dist.get(nb, float("inf")):
                        dist[nb] = nd
                        parent[nb] = (r, c)
                        q.append(nb)
        far = max(dist.items(), key=lambda kv: kv[1])[0]
        return far, parent

    # Check largest connected component of skeleton
    seed = (int(coords[0][0]), int(coords[0][1]))
    u, _ = farthest_from(seed)
    v, parent = farthest_from(u)

    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = v
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def _simplify_rc_path(
    rc_path: Sequence[tuple[int, int]],
    *,
    scale: float,
    simplify_px: float,
) -> list[tuple[float, float]]:
    """Convert `(row, col)` pixel path -> simplified native `(x, y)` coordinates."""
    if len(rc_path) < 2:
        return [((c + 0.5) * scale, (r + 0.5) * scale) for r, c in rc_path]
    pts = [((c + 0.5) * scale, (r + 0.5) * scale) for r, c in rc_path]
    if simplify_px > 0 and len(pts) > 2:
        line = LineString(pts).simplify(simplify_px * scale, preserve_topology=False)
        pts = [(float(x), float(y)) for x, y in line.coords]
    return pts


def _build_whole_cerebellum_mask(
    layer_mask: npt.NDArray[np.integer[Any]],
    *,
    layer_ids: dict[str, int],
    core_close_px: int,
    wm_dcn_close_px: int = 0,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Return `(whole_cb_mask, inner_core_mask)` preserving external pial fissures.

    Two fissure-safe inner-core bridges seal the unannotated deep arbor vitae around DCN
    without ever bridging external pial fissures (which are wrapped in `ML`):
    1. Wide closing on `WM | DCN` (~90 um): bridges the deep white-matter crescent between
       DCN and adjacent lobule WM stems (two adjacent WM stems are separated by ~400+ um
       across a fissure, so this cannot bridge fissures).
    2. Tighter closing on `GCL | WM | DCN` (~42 um): seals thin DCN-to-GCL gaps where a
       lobule has little or no drawn WM.
    """
    tissue: npt.NDArray[np.bool_] = layer_mask > 0
    if not np.any(tissue):
        return tissue, tissue

    gcl_id = layer_ids.get("granular", -1)
    wm_id = layer_ids.get("white_matter", -1)
    dcn_id = layer_ids.get("DCN", -1)
    inner = (layer_mask == gcl_id) | (layer_mask == wm_id) | (layer_mask == dcn_id)
    wm_dcn = (layer_mask == wm_id) | (layer_mask == dcn_id)

    inner_closed = inner.copy()
    if np.any(inner) and core_close_px > 0:
        inner_closed |= _edt_closing(inner, float(core_close_px))
    if np.any(wm_dcn) and wm_dcn_close_px > 0:
        inner_closed |= _edt_closing(wm_dcn, float(wm_dcn_close_px))
    inner_closed = binary_fill_holes(inner_closed)

    whole: npt.NDArray[np.bool_] = binary_fill_holes(tissue | inner_closed)

    # Drop tiny detached specks (< 1% of the largest cerebellar body)
    labeled, n = cc_label(whole)
    if n > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        max_area = int(counts.max())
        keep = np.zeros_like(whole)
        for cid in range(1, n + 1):
            if counts[cid] >= max(200, int(0.01 * max_area)):
                keep |= labeled == cid
        whole = keep

    return whole, inner_closed


def _trace_outer_polygons(
    mask: npt.NDArray[np.bool_],
    *,
    scale: float,
    simplify_px: float,
    min_area_px: float = 100.0,
) -> list[Polygon]:
    if not np.any(mask):
        return []
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    contours: list[npt.NDArray[np.float64]] = find_contours(padded, level=0.5)  # type: ignore[no-untyped-call]
    min_scaled = min_area_px * (scale * scale)
    rings: list[Polygon] = []
    for c in contours:
        if len(c) < 4:
            continue
        xs = (c[:, 1] - 1.0 + 0.5) * scale
        ys = (c[:, 0] - 1.0 + 0.5) * scale
        poly = Polygon(zip(xs, ys, strict=True))
        if not poly.is_valid:
            rep = poly.buffer(0)
            if isinstance(rep, Polygon):
                poly = rep
            elif isinstance(rep, MultiPolygon):
                poly = max(rep.geoms, key=lambda g: g.area)
            else:
                continue
        if poly.area >= min_scaled:
            rings.append(poly)
    rings.sort(key=lambda p: p.area, reverse=True)
    # Keep only exterior components (depth 0)
    exteriors: list[Polygon] = []
    for i, poly in enumerate(rings):
        pt = poly.representative_point()
        if not any(rings[j].contains(pt) for j in range(i)):
            simp = poly.simplify(simplify_px * scale, preserve_topology=True)
            if isinstance(simp, Polygon) and simp.area >= min_scaled:
                exteriors.append(simp)
    return exteriors


def _extract_pcl_lines(
    pcl_mask: npt.NDArray[np.bool_],
    lob_name: str,
    *,
    scale: float,
    native_um_per_px: float,
    min_pixels: int = 25,
    mild_gap_um: float = 45.0,
    min_segment_um: float = 60.0,
) -> list[LineMetric]:
    """Trace editable PCL centerlines for a lobule, handling mild and severe tissue damage.

    - Mild damage (broken endpoints <= `mild_gap_um` apart): stitches the chains cleanly
      across the small tear into a single continuous `PCL Length-Lob <X>` polyline without
      ever bridging opposing banks of a narrow folium.
    - Severe damage (gap > `mild_gap_um` leaving multiple intact segments >= `min_segment_um`):
      emits each intact segment as `PCL Length-Lob <X> (1)`, `(2)`, ... sorted longest-first.
    """
    if int(pcl_mask.sum()) < min_pixels:
        return []
    bbox = _tight_bbox(pcl_mask, margin=6)
    if bbox is None:
        return []
    r0, r1, c0, c1 = bbox
    sub = pcl_mask[r0:r1, c0:c1]
    closed = binary_closing(sub, structure=_disk(2))
    labeled, n_cc = cc_label(closed)
    if n_cc == 0:
        return []

    chains: list[list[tuple[float, float]]] = []
    for cid in range(1, n_cc + 1):
        comp = labeled == cid
        if int(comp.sum()) < min_pixels:
            continue
        skel = _skeletonize(comp)
        rc_local = _longest_skeleton_path(skel)
        if len(rc_local) < 3:
            continue
        rc_path = [(r + r0, c + c0) for r, c in rc_local]
        pts = _simplify_rc_path(rc_path, scale=scale, simplify_px=1.5)
        if len(pts) >= 2 and polyline_length_px(pts) > 0:
            chains.append(pts)

    if not chains:
        return []

    # Greedily stitch chains whose free endpoints are within mild_gap_um (mild tissue tear)
    max_gap_px = mild_gap_um / max(native_um_per_px, 1e-6)
    while len(chains) > 1:
        best_dist = max_gap_px + 1.0
        best_pair: tuple[int, int, bool, bool] | None = None
        for i in range(len(chains)):
            a0, a1 = chains[i][0], chains[i][-1]
            for j in range(i + 1, len(chains)):
                b0, b1 = chains[j][0], chains[j][-1]
                for rev_i, pa in ((True, a0), (False, a1)):
                    for rev_j, pb in ((False, b0), (True, b1)):
                        d = float(math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                        if d < best_dist:
                            best_dist = d
                            best_pair = (i, j, rev_i, rev_j)
        if best_pair is None or best_dist > max_gap_px:
            break
        i, j, rev_i, rev_j = best_pair
        ci = list(reversed(chains[i])) if rev_i else chains[i]
        cj = list(reversed(chains[j])) if rev_j else chains[j]
        chains[i] = ci + cj
        chains.pop(j)

    # Filter tiny post-stitch noise specks (always keep at least the longest chain if > 0)
    scored = [(polyline_length_px(pts), pts) for pts in chains]
    scored.sort(key=lambda item: item[0], reverse=True)
    kept = [item for item in scored if item[0] * native_um_per_px >= min_segment_um]
    if not kept and scored and scored[0][0] > 0:
        kept = [scored[0]]

    multi = len(kept) > 1
    out: list[LineMetric] = []
    for seg_idx, (l_px, pts) in enumerate(kept, start=1):
        suffix = f" ({seg_idx})" if multi else ""
        roi_name = f"PCL Length-Lob {lob_name}{suffix}"
        out.append(
            LineMetric(
                roi_name=roi_name,
                kind="pcl_length",
                target=lob_name,
                points_native=pts,
                length_px=l_px,
                length_um=l_px * native_um_per_px,
            )
        )
    return out


def _extract_axial_line(
    lob_mask: npt.NDArray[np.bool_],
    ml_mask: npt.NDArray[np.bool_],
    wm_mask: npt.NDArray[np.bool_],
    gcl_mask: npt.NDArray[np.bool_],
    whole_cb: npt.NDArray[np.bool_],
    dt_to_core: npt.NDArray[np.float64],
    lob_name: str,
    *,
    scale: float,
    native_um_per_px: float,
    min_pixels: int = 100,
) -> LineMetric | None:
    """Trace medial-axis-weighted axial polyline from WM base to outer ML crown."""
    bbox = _tight_bbox(lob_mask, margin=6)
    if bbox is None:
        return None
    r0, r1, c0, c1 = bbox
    comp = _largest_component(lob_mask[r0:r1, c0:c1])
    if int(comp.sum()) < min_pixels:
        return None

    ml_sub = ml_mask[r0:r1, c0:c1]
    wm_sub = wm_mask[r0:r1, c0:c1]
    gcl_sub = gcl_mask[r0:r1, c0:c1]
    whole_sub = whole_cb[r0:r1, c0:c1]
    core_sub = dt_to_core[r0:r1, c0:c1]

    # 1. Base anchor: deepest point of WM (fallback GCL -> whole lobule) closest to cerebellar core
    base_pool = comp & wm_sub
    if int(base_pool.sum()) < 10:
        base_pool = comp & gcl_sub
    if int(base_pool.sum()) < 10:
        base_pool = comp
    base_coords = np.argwhere(base_pool)
    base_dists = core_sub[base_coords[:, 0], base_coords[:, 1]]
    base_rc = tuple(int(v) for v in base_coords[int(np.argmin(base_dists))])

    # 2. Outer pial ML boundary of this lobule (touches exterior background of whole_cb)
    ext_bg = ~whole_sub
    pial_ml = comp & ml_sub & binary_dilation(ext_bg, structure=_disk(2))
    if not np.any(pial_ml):
        pial_ml = comp & ml_sub
    if not np.any(pial_ml):
        pial_ml = comp & ~binary_erosion(comp)

    # 3. Geodesic distance inside lobule: locate the distal tip of the folium's inner core
    # (GCL|WM) first, then project to the nearest outer pial ML pixel. This keeps the crown
    # endpoint centered on the folium tip instead of drifting into a fissure corner.
    inf_val = 1e6
    unweighted_costs = np.where(comp, 1.0, inf_val)
    mcp_dist = MCP_Geometric(unweighted_costs, fully_connected=True)
    cum_dist, _ = mcp_dist.find_costs(starts=[base_rc])

    core_tip_pool = comp & (gcl_sub | wm_sub)
    if int(core_tip_pool.sum()) < 10:
        core_tip_pool = pial_ml
    core_coords = np.argwhere(core_tip_pool)
    core_gdists = cum_dist[core_coords[:, 0], core_coords[:, 1]]
    valid_core = np.isfinite(core_gdists) & (core_gdists < inf_val * 0.5)
    if not np.any(valid_core):
        return None
    core_coords = core_coords[valid_core]
    core_gdists = core_gdists[valid_core]
    # Take top-2% farthest core pixels and pick the one deepest from lobule walls (centered tip)
    dt_lob = distance_transform_edt(comp)
    max_g = float(core_gdists.max())
    tip_band = core_coords[core_gdists >= max_g * 0.97]
    tip_dts = dt_lob[tip_band[:, 0], tip_band[:, 1]]
    core_tip_rc = tuple(int(v) for v in tip_band[int(np.argmax(tip_dts))])

    pial_coords = np.argwhere(pial_ml)
    pial_gdists = cum_dist[pial_coords[:, 0], pial_coords[:, 1]]
    valid = np.isfinite(pial_gdists) & (pial_gdists < inf_val * 0.5)
    if not np.any(valid):
        return None
    pial_coords = pial_coords[valid]
    d_to_tip = np.hypot(pial_coords[:, 0] - core_tip_rc[0], pial_coords[:, 1] - core_tip_rc[1])
    crown_rc = tuple(int(v) for v in pial_coords[int(np.argmin(d_to_tip))])
    if crown_rc == base_rc:
        return None

    # 4. Medial-axis-weighted shortest path from base -> crown (hugs central spine of curved folia)
    max_dt = max(float(dt_lob.max()), 1.0)
    edge_penalty = 1.0 - np.clip(dt_lob / max_dt, 0.0, 1.0)
    medial_costs = np.where(comp, 1.0 + 4.0 * (edge_penalty**2), inf_val)
    mcp_spine = MCP_Geometric(medial_costs, fully_connected=True)
    mcp_spine.find_costs(starts=[base_rc], ends=[crown_rc])
    rc_path = [(int(r) + r0, int(c) + c0) for r, c in mcp_spine.traceback(crown_rc)]
    if len(rc_path) < 2:
        return None

    pts = _simplify_rc_path(rc_path, scale=scale, simplify_px=6.5)
    length_px = polyline_length_px(pts)
    if length_px <= 0:
        return None

    return LineMetric(
        roi_name=f"Length-Lob {lob_name}",
        kind="axial_length",
        target=lob_name,
        points_native=pts,
        length_px=length_px,
        length_um=length_px * native_um_per_px,
    )


def _extract_axial_line_from_heatmaps(
    lob_mask: npt.NDArray[np.bool_],
    other_lobules_mask: npt.NDArray[np.bool_],
    ml_mask: npt.NDArray[np.bool_],
    wm_mask: npt.NDArray[np.bool_],
    gcl_mask: npt.NDArray[np.bool_],
    whole_cb: npt.NDArray[np.bool_],
    dt_to_core: npt.NDArray[np.float64],
    axial_heatmaps: npt.NDArray[np.float32],
    lob_name: str,
    *,
    scale: float,
    native_um_per_px: float,
    min_pixels: int = 100,
) -> LineMetric | None:
    """Decode `Length-Lob <X>` from learned `(base, tip, spine)` heatmaps inside `lob_mask`.

    Uses a spine-anchored decoding strategy:
    1. Locate `base_rc` from `base_hm` (preferring outside neighbouring lobules, then at the
       shared WM arbor vitae junction, falling back geometrically to the deepest WM/spine
       pixel closest to the cerebellar core without discarding `spine_hm`/`tip_hm`).
    2. Compute spine-weighted (`cum_cost`) and unweighted (`geod`) shortest-path fields from
       `base_rc` inside `comp`, and locate the distal endpoint `spine_tip_rc` of this lobule's
       own connected spine ridge via continuous gap-tolerant progress
       `geod - 0.08 * (cum_cost - geod)`.
    3. Search for an unbiased `tip_hm` peak within a physical radius (~210 um) of
       `spine_tip_rc`, excluding a ~34 um buffer around neighbouring lobules so a neighbour's
       Gaussian tip halo across a shared fissure mouth can never hijack this lobule. When
       `tip_hm` is faint/absent at the true crown, project `spine_tip_rc` forward along the
       spine's terminal tangent onto the exposed outer pial ML rim.
    """
    bbox = _tight_bbox(lob_mask, margin=8)
    if bbox is None:
        return None
    r0, r1, c0, c1 = bbox
    comp = _largest_component(lob_mask[r0:r1, c0:c1])
    if int(comp.sum()) < min_pixels:
        return None

    other_sub = other_lobules_mask[r0:r1, c0:c1]
    base_hm = axial_heatmaps[0, r0:r1, c0:c1]
    tip_hm = axial_heatmaps[1, r0:r1, c0:c1]
    spine_hm = axial_heatmaps[2, r0:r1, c0:c1]
    sp_clamped = np.clip(spine_hm, 0.0, 1.0)

    # If the learned model produced negligible spine AND tip evidence inside this lobule,
    # fall back cleanly to the geometric heuristic.
    if (
        float(np.where(comp, sp_clamped, 0.0).max()) < 0.08
        and float(np.where(comp, tip_hm, 0.0).max()) < 0.08
    ):
        return _extract_axial_line(
            lob_mask,
            ml_mask,
            wm_mask,
            gcl_mask,
            whole_cb,
            dt_to_core,
            lob_name,
            scale=scale,
            native_um_per_px=native_um_per_px,
            min_pixels=min_pixels,
        )

    work_um_per_px = max(native_um_per_px * scale, 1e-6)
    other_buf_px = max(4.0, 34.0 / work_um_per_px)
    search_rad_px = max(20.0, 210.0 / work_um_per_px)
    pial_snap_px = max(4.0, 34.0 / work_um_per_px)
    tangent_lookback_px = max(8, round(100.0 / work_um_per_px))

    comp_dil = binary_dilation(comp, structure=_disk(3))
    safe_base = comp_dil & ~other_sub
    if not np.any(safe_base):
        safe_base = comp

    d_other = (
        distance_transform_edt(~other_sub)
        if np.any(other_sub)
        else np.full(comp.shape, 1e6, dtype=np.float64)
    )
    safe_tip = comp_dil & (d_other > other_buf_px)
    if not np.any(safe_tip):
        safe_tip = comp & (d_other > 3.0)
    if not np.any(safe_tip):
        safe_tip = comp
    comp_coords = np.argwhere(comp)

    def _nearest_in_comp(rc: tuple[int, int]) -> tuple[int, int]:
        if comp[rc[0], rc[1]]:
            return rc
        d = np.hypot(comp_coords[:, 0] - rc[0], comp_coords[:, 1] - rc[1])
        best = comp_coords[int(np.argmin(d))]
        return (int(best[0]), int(best[1]))

    # 1. Base anchor: restrict to proximal inner tissue (WM|GCL) closest to cerebellar core so
    # a stray heatmap activation in distal ML or near the crown tip can never hijack base_rc.
    core_sub = dt_to_core[r0:r1, c0:c1]
    inner_tissue = wm_mask[r0:r1, c0:c1] | gcl_mask[r0:r1, c0:c1]
    comp_core_vals = core_sub[comp]
    c_min = float(comp_core_vals.min())
    c_max = float(comp_core_vals.max())
    proximal = core_sub <= (c_min + 0.55 * max(c_max - c_min, 1.0))

    base_picked: tuple[int, int] | None = None
    for cand_mask, min_pk in (
        (safe_base & inner_tissue & proximal, 0.10),
        (comp_dil & inner_tissue & proximal, 0.10),
        (safe_base & proximal, 0.15),
        (comp_dil & proximal, 0.15),
    ):
        if not np.any(cand_mask):
            continue
        masked_base = np.where(cand_mask, base_hm, -1.0)
        b_max = float(masked_base.max())
        if b_max >= min_pk:
            br, bc = np.unravel_index(int(np.argmax(masked_base)), masked_base.shape)
            # Local weighted centroid around the peak reduces single-pixel discretization jitter
            pr0, pr1 = max(0, int(br) - 3), min(comp.shape[0], int(br) + 4)
            pc0, pc1 = max(0, int(bc) - 3), min(comp.shape[1], int(bc) + 4)
            patch = np.where(
                cand_mask[pr0:pr1, pc0:pc1], np.clip(base_hm[pr0:pr1, pc0:pc1], 0.0, None), 0.0
            )
            if float(patch.sum()) > 1e-6:
                rr, cc = np.mgrid[pr0:pr1, pc0:pc1]
                br_f = round(float((patch * rr).sum() / patch.sum()))
                bc_f = round(float((patch * cc).sum() / patch.sum()))
                base_picked = _nearest_in_comp((br_f, bc_f))
            else:
                base_picked = _nearest_in_comp((int(br), int(bc)))
            break

    if base_picked is not None:
        base_rc = base_picked
    else:
        base_pool = comp & wm_mask[r0:r1, c0:c1]
        if int(base_pool.sum()) < 10:
            base_pool = comp & (sp_clamped >= 0.20) & proximal
        if int(base_pool.sum()) < 10:
            base_pool = comp & gcl_mask[r0:r1, c0:c1]
        if int(base_pool.sum()) < 10:
            base_pool = comp
        b_coords = np.argwhere(base_pool)
        best_b = b_coords[int(np.argmin(core_sub[b_coords[:, 0], b_coords[:, 1]]))]
        base_rc = (int(best_b[0]), int(best_b[1]))

    # 2. Spine-weighted + unweighted shortest-path fields from base_rc
    inf_val = 1e6
    dt_lob = distance_transform_edt(comp)
    max_dt = max(float(dt_lob.max()), 1.0)
    medial_pen = 1.0 - np.clip(dt_lob / max_dt, 0.0, 1.0)
    costs = np.where(comp, 1.0 + 18.0 * ((1.0 - sp_clamped) ** 2) + 1.5 * (medial_pen**2), inf_val)
    mcp_sp = MCP_Geometric(costs, fully_connected=True)
    cum_cost, _ = mcp_sp.find_costs(starts=[base_rc])

    unweighted = np.where(comp, 1.0, inf_val)
    mcp_geo = MCP_Geometric(unweighted, fully_connected=True)
    geod, _ = mcp_geo.find_costs(starts=[base_rc])

    # Distal endpoint of this lobule's own connected spine ridge (bridges small dips,
    # strongly penalizes stepping off-spine into zero-spine territory toward neighbours).
    valid_geo = comp & np.isfinite(geod) & (geod < inf_val * 0.5)
    if not np.any(valid_geo):
        return None
    extra_cost = np.maximum(cum_cost - geod, 0.0)
    progress = np.where(valid_geo, geod - 0.08 * extra_cost, -1e9)
    sp_r, sp_c = np.unravel_index(int(np.argmax(progress)), progress.shape)
    spine_tip_rc = (int(sp_r), int(sp_c))

    # 3. Outer exposed pial ML rim (preferring pixels away from neighbouring lobules)
    ext_bg = ~whole_cb[r0:r1, c0:c1]
    pial_ml_all = comp & ml_mask[r0:r1, c0:c1] & binary_dilation(ext_bg, structure=_disk(2))
    pial_ml_safe = pial_ml_all & safe_tip
    pial_ml = pial_ml_safe if np.any(pial_ml_safe) else pial_ml_all

    # 4. Anchor crown tip near spine_tip_rc: local tip_hm peak or forward-tangent pial projection
    yy, xx = np.indices(comp.shape)
    d_to_sp = np.hypot(yy - spine_tip_rc[0], xx - spine_tip_rc[1])
    local_tip = np.where(safe_tip & (d_to_sp <= search_rad_px), tip_hm, -1.0)
    if float(local_tip.max()) >= 0.15:
        tr, tc = np.unravel_index(int(np.argmax(local_tip)), local_tip.shape)
        tip_raw = (int(tr), int(tc))
        if np.any(pial_ml):
            p_coords = np.argwhere(pial_ml)
            d_p = np.hypot(p_coords[:, 0] - tip_raw[0], p_coords[:, 1] - tip_raw[1])
            best_i = int(np.argmin(d_p))
            if float(d_p[best_i]) <= pial_snap_px:
                crown_rc = (int(p_coords[best_i, 0]), int(p_coords[best_i, 1]))
            else:
                crown_rc = _nearest_in_comp(tip_raw)
        else:
            crown_rc = _nearest_in_comp(tip_raw)
    else:
        sp_trace = mcp_sp.traceback(spine_tip_rc)
        vr, vc = 0.0, 0.0
        if len(sp_trace) >= 8:
            k_back = min(len(sp_trace) - 1, tangent_lookback_px)
            p_prev = sp_trace[-1 - k_back]
            dr_v = float(spine_tip_rc[0] - p_prev[0])
            dc_v = float(spine_tip_rc[1] - p_prev[1])
            vn = float(np.hypot(dr_v, dc_v))
            if vn > 1e-3:
                vr, vc = dr_v / vn, dc_v / vn

        if np.any(pial_ml):
            p_coords = np.argwhere(pial_ml)
            dr_p = p_coords[:, 0] - spine_tip_rc[0]
            dc_p = p_coords[:, 1] - spine_tip_rc[1]
            dist_p = np.hypot(dr_p, dc_p)
            if vr != 0.0 or vc != 0.0:
                cos_ang = (dr_p * vr + dc_p * vc) / np.maximum(dist_p, 1.0)
                score = (
                    dist_p * (1.6 - 0.6 * np.clip(cos_ang, -1.0, 1.0))
                    - 25.0 * tip_hm[p_coords[:, 0], p_coords[:, 1]]
                )
                best_i = int(np.argmin(score))
            else:
                best_i = int(np.argmin(dist_p))
            crown_rc = (int(p_coords[best_i, 0]), int(p_coords[best_i, 1]))
        else:
            crown_rc = spine_tip_rc

    if crown_rc == base_rc:
        return _extract_axial_line(
            lob_mask,
            ml_mask,
            wm_mask,
            gcl_mask,
            whole_cb,
            dt_to_core,
            lob_name,
            scale=scale,
            native_um_per_px=native_um_per_px,
            min_pixels=min_pixels,
        )

    rc_path = [(int(r) + r0, int(c) + c0) for r, c in mcp_sp.traceback(crown_rc)]
    if len(rc_path) < 2:
        return None

    pts = _simplify_rc_path(rc_path, scale=scale, simplify_px=6.5)
    length_px = polyline_length_px(pts)
    if length_px <= 0:
        return None
    return LineMetric(
        roi_name=f"Length-Lob {lob_name}",
        kind="axial_length",
        target=lob_name,
        points_native=pts,
        length_px=length_px,
        length_um=length_px * native_um_per_px,
    )


def _stitch_close_components(
    mask: npt.NDArray[np.bool_],
    *,
    max_gap_px: float,
    min_component_px: int = 8,
) -> npt.NDArray[np.bool_]:
    """Connect fissure seam components within `max_gap_px` of the main chain."""
    conn8 = np.ones((3, 3), dtype=np.int8)
    labeled, n = cc_label(mask, structure=conn8)
    if n <= 1:
        return mask

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    if max_gap_px <= 0:
        best0: npt.NDArray[np.bool_] = labeled == int(np.argmax(counts))
        return best0
    valid_ids = [cid for cid in range(1, n + 1) if int(counts[cid]) >= min_component_px]
    if len(valid_ids) <= 1:
        best1: npt.NDArray[np.bool_] = labeled == int(np.argmax(counts))
        return best1

    main_id = max(valid_ids, key=lambda cid: int(counts[cid]))
    keep_ids: set[int] = {main_id}
    comp_pts = {cid: np.argwhere(labeled == cid) for cid in valid_ids}
    bridges: list[tuple[tuple[int, int], tuple[int, int]]] = []

    changed = True
    while changed:
        changed = False
        for cid in valid_ids:
            if cid in keep_ids:
                continue
            pts_c = comp_pts[cid]
            pc = pts_c[:: max(1, len(pts_c) // 200)]
            best_d = float("inf")
            best_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
            for kid in keep_ids:
                pts_k = comp_pts[kid]
                pk = pts_k[:: max(1, len(pts_k) // 200)]
                d2 = ((pc[:, None, :] - pk[None, :, :]) ** 2).sum(axis=2)
                flat_i = int(np.argmin(d2))
                d = math.sqrt(float(d2.ravel()[flat_i]))
                if d < best_d:
                    best_d = d
                    i_c, i_k = divmod(flat_i, len(pk))
                    best_pair = (
                        (int(pc[i_c, 0]), int(pc[i_c, 1])),
                        (int(pk[i_k, 0]), int(pk[i_k, 1])),
                    )
            if best_d <= max_gap_px and best_pair is not None:
                keep_ids.add(cid)
                bridges.append(best_pair)
                changed = True

    comp: npt.NDArray[np.bool_] = np.isin(labeled, list(keep_ids))
    for (r_s, c_s), (r_e, c_e) in bridges:
        steps = max(abs(r_e - r_s), abs(c_e - c_s), 1)
        rs = np.round(np.linspace(r_s, r_e, steps + 1)).astype(int)
        cs = np.round(np.linspace(c_s, c_e, steps + 1)).astype(int)
        comp[rs, cs] = True
        # Ensure 4-connectivity along diagonal bridge steps as well
        if len(rs) > 1:
            comp[rs[:-1], cs[1:]] = True
    # Return the single 8-connected stitched component
    labeled_out, n_out = cc_label(comp, structure=conn8)
    if n_out <= 1:
        return comp
    out_counts = np.bincount(labeled_out.ravel())
    out_counts[0] = 0
    best_out = int(np.argmax(out_counts))
    out: npt.NDArray[np.bool_] = labeled_out == best_out
    return out


def _extract_fissure_line(
    ml_a: npt.NDArray[np.bool_],
    ml_b: npt.NDArray[np.bool_],
    dt_envelope: npt.NDArray[np.float64],
    dt_to_core: npt.NDArray[np.float64],
    pair_name: str,
    *,
    scale: float,
    native_um_per_px: float,
    empty_bg: npt.NDArray[np.bool_] | None = None,
    closed_env: npt.NDArray[np.bool_] | None = None,
    max_cleft_gap_px: float = 3.5,
    wide_cleft_um: float = 65.0,
    bisector_tol_um: float = 6.0,
    cos_thresh: float = -0.50,
    stitch_gap_um: float = 120.0,
    min_length_px: float = 15.0,
) -> LineMetric | None:
    """Trace curved fissure midline polyline from outer mouth to deep apex.

    Combines tight-contact ML seams (`<= max_cleft_gap_px`) with wide-cleft Voronoi
    bisector pixels strictly inside empty background (`empty_bg & closed_env`) between
    opposing ML banks (`cos(v_a, v_b) <= cos_thresh`), preventing both premature
    truncation on wide cryo-clefts and overshoot past the fissure mouth or deep apex.
    """
    um_per_mask_px = max(native_um_per_px * scale, 1e-6)
    tight_px = max(max_cleft_gap_px, 10.0 / um_per_mask_px)
    wide_px = max(tight_px, wide_cleft_um / um_per_mask_px)
    bis_tol_px = max(1.8, bisector_tol_um / um_per_mask_px)
    margin = math.ceil(wide_px) + 4

    bb_a = _tight_bbox(ml_a, margin=margin)
    bb_b = _tight_bbox(ml_b, margin=margin)
    if bb_a is None or bb_b is None:
        return None
    # Intersection of expanded bounding boxes -- instant rejection for non-adjacent lobules
    r0, r1 = max(bb_a[0], bb_b[0]), min(bb_a[1], bb_b[1])
    c0, c1 = max(bb_a[2], bb_b[2]), min(bb_a[3], bb_b[3])
    if r1 <= r0 or c1 <= c0:
        return None

    sub_a = ml_a[r0:r1, c0:c1]
    sub_b = ml_b[r0:r1, c0:c1]
    if not np.any(sub_a) or not np.any(sub_b):
        return None
    dt_a_raw, idx_a = distance_transform_edt(~sub_a, return_indices=True)
    dt_b_raw, idx_b = distance_transform_edt(~sub_b, return_indices=True)
    dt_a = np.asarray(dt_a_raw, dtype=np.float64)
    dt_b = np.asarray(dt_b_raw, dtype=np.float64)
    tight_seam: npt.NDArray[np.bool_] = (dt_a <= tight_px) & (dt_b <= tight_px)

    if wide_px > tight_px and cos_thresh > -1.0:
        rr, cc = np.indices(sub_a.shape, dtype=np.float64)
        va_r = idx_a[0].astype(np.float64) - rr
        va_c = idx_a[1].astype(np.float64) - cc
        vb_r = idx_b[0].astype(np.float64) - rr
        vb_c = idx_b[1].astype(np.float64) - cc
        denom = dt_a * dt_b
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_ab = np.where(denom > 1e-6, (va_r * vb_r + va_c * vb_c) / denom, 0.0)

        cleft_space: npt.NDArray[np.bool_] = (
            empty_bg[r0:r1, c0:c1] if empty_bg is not None else (~sub_a & ~sub_b)
        )
        if closed_env is not None:
            cleft_space = cleft_space & closed_env[r0:r1, c0:c1]

        wide_seam: npt.NDArray[np.bool_] = (
            cleft_space
            & (dt_a <= wide_px)
            & (dt_b <= wide_px)
            & (np.abs(dt_a - dt_b) <= bis_tol_px)
            & (cos_ab <= cos_thresh)
        )
        seam: npt.NDArray[np.bool_] = tight_seam | wide_seam
    else:
        seam = tight_seam

    if int(seam.sum()) < 10:
        return None

    closed = binary_closing(seam, structure=_disk(2))
    comp = _stitch_close_components(
        closed,
        max_gap_px=stitch_gap_um / um_per_mask_px,
    )
    skel = _skeletonize(comp)
    rc_local = _longest_skeleton_path(skel)
    if len(rc_local) < 3:
        return None
    rc_path = [(r + r0, c + c0) for r, c in rc_local]

    # Orient mouth (outer, small dt_envelope / large dt_to_core) -> apex (deep, small dt_to_core)
    r0, c0 = rc_path[0]
    r1, c1 = rc_path[-1]
    score0 = float(dt_envelope[r0, c0]) - 0.35 * float(dt_to_core[r0, c0])
    score1 = float(dt_envelope[r1, c1]) - 0.35 * float(dt_to_core[r1, c1])
    if score0 > score1:
        rc_path = list(reversed(rc_path))

    curved_pts = _simplify_rc_path(rc_path, scale=scale, simplify_px=2.0)
    curved_px = polyline_length_px(curved_pts)
    if curved_px < min_length_px * scale:
        return None

    return LineMetric(
        roi_name=f"Fissure Depth-{pair_name}",
        kind="fissure_curved",
        target=pair_name,
        points_native=curved_pts,
        length_px=curved_px,
        length_um=curved_px * native_um_per_px,
    )


def extract_morphometrics(
    layer_mask: npt.NDArray[np.integer[Any]],
    lobule_mask: npt.NDArray[np.integer[Any]] | None,
    *,
    layer_names: Sequence[str],
    lobule_names: Sequence[str] | None,
    scale: float = 2.0,
    native_um_per_px: float = 1.42,
    axial_heatmaps: npt.NDArray[np.float32] | None = None,
) -> MorphometricsResult:
    """Compute whole-cerebellum outline + PCL, axial (curved & direct), and fissure metrics."""
    if native_um_per_px <= 0:
        raise ValueError(f"native_um_per_px must be positive, got {native_um_per_px}")

    layer_ids = {name: idx for idx, name in enumerate(layer_names)}
    ml_id = layer_ids.get("molecular", -1)
    pcl_id = layer_ids.get("purkinje", -1)
    gcl_id = layer_ids.get("granular", -1)
    wm_id = layer_ids.get("white_matter", -1)
    dcn_id = layer_ids.get("DCN", -1)

    core_close_px = max(4, round(42.0 / (native_um_per_px * scale)))
    wm_dcn_close_px = max(8, round(95.0 / (native_um_per_px * scale)))
    whole_cb, _ = _build_whole_cerebellum_mask(
        layer_mask,
        layer_ids=layer_ids,
        core_close_px=core_close_px,
        wm_dcn_close_px=wm_dcn_close_px,
    )
    outline_polys = _trace_outer_polygons(whole_cb, scale=scale, simplify_px=1.0)
    outline_area_px2 = sum(float(p.area) for p in outline_polys)
    px2_to_um2 = native_um_per_px * native_um_per_px
    raw_tissue_px2 = float(int((layer_mask > 0).sum())) * (scale * scale)

    whole_outline = WholeCerebellumOutline(
        polygons_native=outline_polys,
        area_px2=outline_area_px2,
        area_um2=outline_area_px2 * px2_to_um2,
        annotated_plus_dcn_area_px2=raw_tissue_px2,
        annotated_plus_dcn_area_um2=raw_tissue_px2 * px2_to_um2,
    )

    if lobule_mask is None or lobule_names is None or not np.any(whole_cb):
        return MorphometricsResult(whole_cerebellum=whole_outline)

    # Cerebellar core reference for axial base & fissure orientation:
    # DCN (when present); otherwise the deepest 20% of whole_cb interior.
    dcn_mask: npt.NDArray[np.bool_] = layer_mask == dcn_id
    if np.any(dcn_mask):
        core_ref = dcn_mask
    else:
        dt_whole = distance_transform_edt(whole_cb)
        deep_thresh = 0.80 * float(dt_whole.max()) if np.any(whole_cb) else 0.0
        core_ref = dt_whole >= deep_thresh
    if not np.any(core_ref):
        core_ref = whole_cb
    dt_to_core = distance_transform_edt(~core_ref)

    # Outer closed envelope for fissure mouth vs apex orientation (~75 um closing bridges slits)
    env_close_px = max(6, round(75.0 / (native_um_per_px * scale)))
    closed_env = _edt_closing(whole_cb, float(env_close_px))
    dt_envelope = distance_transform_edt(closed_env)

    ml_all = layer_mask == ml_id
    pcl_all = layer_mask == pcl_id
    gcl_all = layer_mask == gcl_id
    wm_all = layer_mask == wm_id
    cortex_all = ml_all | pcl_all | gcl_all | wm_all

    lob_name_to_id = {
        name: idx
        for idx, name in enumerate(lobule_names)
        if idx != 0 and name not in ("background", "n/a", "other")
    }

    pcl_lines: list[LineMetric] = []
    axial_lengths: list[LineMetric] = []

    present_lobules: set[str] = set()
    for lob_name, lob_id in lob_name_to_id.items():
        lob_m = (lobule_mask == lob_id) & cortex_all
        if int(lob_m.sum()) < 50:
            continue
        present_lobules.add(lob_name)

        pcl_m = (lobule_mask == lob_id) & pcl_all
        pcl_lines.extend(
            _extract_pcl_lines(pcl_m, lob_name, scale=scale, native_um_per_px=native_um_per_px)
        )

        if axial_heatmaps is not None:
            other_lobules = (lobule_mask > 0) & (lobule_mask != lob_id) & cortex_all
            ax_line = _extract_axial_line_from_heatmaps(
                lob_m,
                other_lobules,
                ml_all,
                wm_all,
                gcl_all,
                whole_cb,
                dt_to_core,
                axial_heatmaps,
                lob_name,
                scale=scale,
                native_um_per_px=native_um_per_px,
            )
        else:
            ax_line = _extract_axial_line(
                lob_m,
                ml_all,
                wm_all,
                gcl_all,
                whole_cb,
                dt_to_core,
                lob_name,
                scale=scale,
                native_um_per_px=native_um_per_px,
            )
        if ax_line is not None:
            axial_lengths.append(ax_line)

    # Fissures between canonical adjacent lobules
    empty_bg: npt.NDArray[np.bool_] = layer_mask == 0
    fissure_curved: list[LineMetric] = []
    candidate_pairs = (*VERMIS_FISSURE_PAIRS, *HEMISPHERE_FISSURE_PAIRS)
    for a_name, b_name in candidate_pairs:
        if a_name not in present_lobules or b_name not in present_lobules:
            continue
        ml_a = (lobule_mask == lob_name_to_id[a_name]) & ml_all
        ml_b = (lobule_mask == lob_name_to_id[b_name]) & ml_all
        fis = _extract_fissure_line(
            ml_a,
            ml_b,
            dt_envelope,
            dt_to_core,
            f"{a_name}|{b_name}",
            scale=scale,
            native_um_per_px=native_um_per_px,
            empty_bg=empty_bg,
            closed_env=closed_env,
        )
        if fis is not None:
            fissure_curved.append(fis)

    return MorphometricsResult(
        whole_cerebellum=whole_outline,
        pcl_lengths=pcl_lines,
        axial_lengths=axial_lengths,
        fissure_curved=fissure_curved,
    )
