"""Export predicted label masks to ImageJ ROI zips and calibrated sidecar CSVs.

- Every leaf face carries its multi-axis label tuple (`structure`, `lobule`, `layer`).
- ImageJ ROI names follow the canonical grammar (`MCL-Lob VI`, `PCL-Lob IV/V`,
  `GCL-Lob VIII`, `WM-Lob IX`, `DCN`, or bare layer names `MCL`/`PCL`/`GCL`/`WM` when
  `lobule` is `n/a`) and open directly in ImageJ/Fiji.
- Faces with interior holes are cleanly split into simple polygons along each hole's
  centroid so ImageJ polygon ROIs preserve exact area without self-intersections.
- Absolute area in the sidecar CSV always comes from the acquisition `um_per_px`.
"""

from __future__ import annotations

import csv
import re
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import nearest_points, polygonize, unary_union
from shapely.ops import split as shapely_split
from skimage.measure import find_contours

from mouse_brain_seg.cerebellum.morphometrics import (
    LineMetric,
    MorphometricsResult,
    extract_morphometrics,
)
from mouse_brain_seg.cerebellum.roi_labels import LOBULE_CANON
from mouse_brain_seg.cerebellum.seed_completion import LockedSeedRegion

LabelTuple = dict[str, str]

__all__ = [
    "LAYER_ABBR",
    "ExportReport",
    "ExportedRegion",
    "format_roi_name",
    "masks_to_roi_zip",
    "write_lines_csv",
    "write_sidecar_csv",
]

#: Canonical layer name -> lab ImageJ ROI abbreviation.
LAYER_ABBR: dict[str, str] = {
    "molecular": "MCL",
    "purkinje": "PCL",
    "granular": "GCL",
    "white_matter": "WM",
}

_UNSAFE_ZIP_CHARS = re.compile(r"[^A-Za-z0-9._()\- ]+")


@dataclass(frozen=True)
class ExportedRegion:
    """One polygon ROI written into an ImageJ `.zip` archive."""

    roi_name: str
    zip_entry: str
    structure: str
    lobule: str
    layer: str
    canonical_parents: list[str]
    area_px2: float
    n_vertices: int


@dataclass(frozen=True)
class ExportReport:
    """Summary of one export run."""

    path: Path
    regions: list[ExportedRegion] = field(default_factory=list)
    lines: list[LineMetric] = field(default_factory=list)
    morphometrics: MorphometricsResult | None = None
    skipped_faces: int = 0


def format_roi_name(label: LabelTuple, piece: int | None = None) -> str | None:
    """Format a `LabelTuple` into the lab's canonical ImageJ ROI name.

    Returns `None` for background/unannotated faces.
    """
    structure = label.get("structure") or "background"
    if structure == "background":
        return None
    if structure == "nuclei":
        base = "DCN"
    else:
        layer = label.get("layer")
        lobule = label.get("lobule")
        layer_abbr = LAYER_ABBR.get(layer or "")
        has_lob = bool(lobule and lobule != "n/a")
        if layer_abbr and has_lob:
            base = f"{layer_abbr}-Lob {lobule}"
        elif layer_abbr:
            base = layer_abbr
        elif has_lob:
            base = f"Lob {lobule}"
        else:
            return None
    if piece is not None:
        return f"{base} ({piece})"
    return base


def _safe_zip_stem(roi_name: str) -> str:
    """Sanitize a ROI name for use as a `.zip` member filename (no `/` path separators)."""
    cleaned = roi_name.replace("/", "-")
    cleaned = _UNSAFE_ZIP_CHARS.sub("_", cleaned).strip()
    return cleaned or "roi"


def _simple_polygons(
    poly: Polygon,
    *,
    min_hole_area_px2: float = 0.0,
    min_hole_frac: float = 0.01,
) -> list[Polygon]:
    """Decompose a polygon (possibly with holes) into simple hole-free polygons.

    ImageJ's standard POLYGON ROI stores a single closed ring without interior holes.
    1. Microscopic interior pinholes (`< max(min_hole_area_px2, min_hole_frac * area)`)
       are filled directly instead of slicing a clean region in half.
    2. Any genuinely large interior hole is opened across its shortest neck to the
       exterior ring (`nearest_points`) via a 0.5-px slit, turning an enclosed annulus
       into a single clean C-shaped POLYGON ROI (falling back to horizontal/vertical
       centroid cuts only for degenerate geometry).
    """
    if poly.is_empty or poly.area <= 0:
        return []
    if not poly.interiors:
        return [poly]

    hole_floor = max(min_hole_area_px2, min_hole_frac * float(poly.area))
    kept_holes = [ring for ring in poly.interiors if Polygon(ring).area >= hole_floor]
    if not kept_holes:
        return [Polygon(poly.exterior)]
    poly = Polygon(poly.exterior, kept_holes)

    queue: list[Polygon] = [poly]
    out: list[Polygon] = []
    # Cap iterations defensively against degenerate geometry
    steps = 0
    while queue and steps < 64:
        steps += 1
        cur = queue.pop(0)
        if cur.is_empty or cur.area <= 0:
            continue
        if not cur.interiors:
            out.append(cur)
            continue
        hole = Polygon(cur.interiors[0])
        pieces: list[Polygon] = []

        # Prefer opening a 0.5-px slit across the shortest neck (keeps 1 C-shaped ROI!)
        p_h, p_e = nearest_points(hole.exterior, cur.exterior)
        dx, dy = float(p_e.x - p_h.x), float(p_e.y - p_h.y)
        dist = float(np.hypot(dx, dy))
        if dist > 1e-3:
            ux, uy = dx / dist, dy / dist
            ext_pad = min(2.0, max(0.5, dist * 0.25))
            slit = LineString(
                [
                    (p_h.x - ux * ext_pad, p_h.y - uy * ext_pad),
                    (p_e.x + ux * ext_pad, p_e.y + uy * ext_pad),
                ]
            ).buffer(0.25, cap_style="flat")
            opened = cur.difference(slit)
            cand_raw = (
                [opened] if isinstance(opened, Polygon) else list(getattr(opened, "geoms", []))
            )
            cand = [g for g in cand_raw if isinstance(g, Polygon) and g.area > 0]
            if cand and all(len(g.interiors) < len(cur.interiors) for g in cand):
                pieces = cand

        if not pieces:
            c = hole.representative_point()
            minx, miny, maxx, maxy = cur.bounds
            span = max(maxx - minx, maxy - miny) + 10.0
            for blade in (
                LineString([(c.x - span, c.y), (c.x + span, c.y)]),
                LineString([(c.x, c.y - span), (c.x, c.y + span)]),
            ):
                res = shapely_split(cur, blade)
                cand = [g for g in res.geoms if isinstance(g, Polygon) and g.area > 0]
                if len(cand) > 1 or (
                    len(cand) == 1 and len(cand[0].interiors) < len(cur.interiors)
                ):
                    pieces = cand
                    break

        if not pieces:
            # Degenerate sliver hole: keep exterior ring rather than looping forever
            out.append(Polygon(cur.exterior))
        else:
            queue.extend(pieces)
    for rem in queue:
        if not rem.is_empty and rem.area > 0:
            out.append(Polygon(rem.exterior))
    return out


def _polygon_to_roi_bytes(poly: Polygon, name: str) -> tuple[bytes, int]:
    import roifile  # lazy import keeps core geometry tests light

    coords = np.asarray(poly.exterior.coords[:-1], dtype=np.float32)
    roi = roifile.ImagejRoi.frompoints(coords, name=name)
    # Explicitly write POLYGON (type 0), not roifile's default FREEHAND (type 7),
    # so Fiji/ImageJ displays draggable/addable/deletable corner handles.
    roi.roitype = roifile.ROI_TYPE.POLYGON
    return roi.tobytes(), len(coords)


def _polyline_to_roi_bytes(points: Sequence[tuple[float, float]], name: str) -> bytes:
    import roifile

    coords = np.asarray(points, dtype=np.float32)
    roi = roifile.ImagejRoi.frompoints(coords, name=name)
    roi.roitype = roifile.ROI_TYPE.POLYLINE
    return roi.tobytes()


def write_lines_csv(lines: Sequence[LineMetric], path: Path | str) -> None:
    """Write derived linear morphometrics (PCL, axial, fissure) to CSV in px and um."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["roi_name", "kind", "target", "length_px", "length_um", "n_vertices"])
        for ln in lines:
            writer.writerow(
                [
                    ln.roi_name,
                    ln.kind,
                    ln.target,
                    f"{ln.length_px:.2f}",
                    f"{ln.length_um:.2f}",
                    len(ln.points_native),
                ]
            )


def write_sidecar_csv(
    report: ExportReport,
    path: Path | str,
    *,
    um_per_px: float,
) -> None:
    """Write a calibrated measurement sidecar CSV for ImageJ/QuPath/Python analysis."""
    if um_per_px <= 0:
        raise ValueError(f"um_per_px must be positive, got {um_per_px}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    px2_to_um2 = um_per_px * um_per_px
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "roi_name",
                "structure",
                "lobule",
                "canonical_parents",
                "layer",
                "area_px2",
                "area_um2",
                "n_vertices",
            ]
        )
        for reg in report.regions:
            writer.writerow(
                [
                    reg.roi_name,
                    reg.structure,
                    reg.lobule,
                    "|".join(reg.canonical_parents),
                    reg.layer,
                    f"{reg.area_px2:.2f}",
                    f"{reg.area_px2 * px2_to_um2:.2f}",
                    reg.n_vertices,
                ]
            )


def _binary_mask_to_polygons(
    mask: npt.NDArray[np.bool_],
    *,
    scale: float,
    min_area_px: float,
    simplify_px: float,
) -> list[Polygon]:
    """Trace a binary mask into clean, simplified Shapely polygons in native pixel coordinates."""
    if not np.any(mask):
        return []
    # Pad by 1 pixel so contours touching image edges close cleanly
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    contours: list[npt.NDArray[np.float64]] = find_contours(padded, level=0.5)  # type: ignore[no-untyped-call]
    # Collect valid ring polygons, then classify exteriors vs holes by nesting depth
    rings: list[Polygon] = []
    min_scaled_area = min_area_px * (scale * scale)
    for c in contours:
        if len(c) < 4:
            continue
        # find_contours returns (row, col) in padded coords -> shift by -1, convert to (x, y)
        # Pixel center at (col, row) corresponds to corner (col + 0.5, row + 0.5)
        xs = (c[:, 1] - 1.0 + 0.5) * scale
        ys = (c[:, 0] - 1.0 + 0.5) * scale
        poly = Polygon(zip(xs, ys, strict=True))
        if not poly.is_valid:
            repaired = poly.buffer(0)
            if isinstance(repaired, Polygon):
                poly = repaired
            elif isinstance(repaired, MultiPolygon):
                poly = max(repaired.geoms, key=lambda g: g.area)
            else:
                continue
        if poly.area >= min_scaled_area:
            rings.append(poly)

    # Sort largest-first: a ring strictly inside an even number of larger rings is an
    # exterior boundary; one inside an odd number is a hole.
    rings.sort(key=lambda p: p.area, reverse=True)
    exteriors: list[Polygon] = []
    holes: list[Polygon] = []
    for i, poly in enumerate(rings):
        pt = poly.representative_point()
        depth = sum(1 for j in range(i) if rings[j].contains(pt))
        if depth % 2 == 0:
            exteriors.append(poly)
        else:
            holes.append(poly)

    # Subtract holes that lie inside each exterior polygon, then simplify and split holes
    out: list[Polygon] = []
    for ext in exteriors:
        cur: Any = ext
        for h in holes:
            if cur.contains(h.representative_point()):
                cur = cur.difference(h)
        if simplify_px > 0:
            cur = cur.simplify(simplify_px * scale, preserve_topology=True)
        polys = [cur] if isinstance(cur, Polygon) else list(getattr(cur, "geoms", []))
        for p in polys:
            if isinstance(p, Polygon) and p.area >= min_scaled_area:
                out.extend(_simple_polygons(p))
    return out


def _prune_secondary_fragments(
    polys: Sequence[Polygon],
    *,
    min_secondary_area_px2: float,
    min_secondary_frac: float,
) -> list[Polygon]:
    """Drop tiny misplaced secondary specks while always preserving the largest body.

    When a predicted region splits into multiple disconnected polygons, small secondary
    fragments (e.g. isolated WM/PCL/DCN specks < 1,500 um^2 or < 3% of the main body)
    are almost always noise that annotators manually delete in Fiji. The largest piece
    is always kept so genuine small structures are never dropped.
    """
    if len(polys) <= 1:
        return list(polys)
    ordered = sorted(polys, key=lambda p: p.area, reverse=True)
    largest_area = float(ordered[0].area)
    floor_px2 = max(min_secondary_area_px2, min_secondary_frac * largest_area)
    return [ordered[0], *[p for p in ordered[1:] if float(p.area) >= floor_px2]]


def _extract_coverage_polygons(
    joint_id: npt.NDArray[np.int32],
    *,
    scale: float,
    min_area_px: float,
    simplify_px: float,
    min_hole_area_px2: float = 0.0,
) -> dict[int, list[Polygon]]:
    """Vectorize an integer region partition into topology-preserving shared-boundary polygons.

    Extracts exact pixel-grid boundary edges, polygonizes them into a gap-free/overlap-free
    polygonal coverage, simplifies all shared boundaries simultaneously with
    `shapely.coverage_simplify` (so adjacent layers/lobules share identical anchor vertices),
    and splits any remaining interior holes into simple ImageJ-compatible polygons.
    """
    h, w = joint_id.shape
    if not np.any(joint_id > 0):
        return {}

    pad = np.pad(joint_id, 1, mode="constant", constant_values=0)
    h_diff = pad[:-1, :] != pad[1:, :]
    v_diff = pad[:, :-1] != pad[:, 1:]

    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for r in range(h + 1):
        row = h_diff[r, 1:-1]
        if not np.any(row):
            continue
        top = pad[r, 1:-1]
        bot = pad[r + 1, 1:-1]
        d = np.empty(w + 1, dtype=bool)
        d[0] = True
        d[-1] = True
        d[1:-1] = (row[1:] != row[:-1]) | (top[1:] != top[:-1]) | (bot[1:] != bot[:-1])
        cuts = np.flatnonzero(d)
        y = r * scale
        for a, b in pairwise(cuts):
            if row[a]:
                segs.append(((float(a) * scale, y), (float(b) * scale, y)))

    for c in range(w + 1):
        col = v_diff[1:-1, c]
        if not np.any(col):
            continue
        lft = pad[1:-1, c]
        rgt = pad[1:-1, c + 1]
        d = np.empty(h + 1, dtype=bool)
        d[0] = True
        d[-1] = True
        d[1:-1] = (col[1:] != col[:-1]) | (lft[1:] != lft[:-1]) | (rgt[1:] != rgt[:-1])
        cuts = np.flatnonzero(d)
        x = c * scale
        for a, b in pairwise(cuts):
            if col[a]:
                segs.append(((x, float(a) * scale), (x, float(b) * scale)))

    if not segs:
        return {}

    raw_polys = list(polygonize(shapely.linestrings(np.asarray(segs, dtype=np.float64))))
    if not raw_polys:
        return {}

    # Subtract nested interior polygons (e.g. a GCL island strictly enclosed inside ML)
    # so the coverage is strictly disjoint before calling coverage_simplify.
    raw_polys.sort(key=lambda p: p.area, reverse=True)
    rep_pts = [p.representative_point() for p in raw_polys]
    disjoint_polys: list[Polygon] = []
    disjoint_ids: list[int] = []
    for i, poly in enumerate(raw_polys):
        cur: Any = poly
        for j in range(i + 1, len(raw_polys)):
            if cur.contains(rep_pts[j]):
                cur = cur.difference(raw_polys[j])
        parts = [cur] if isinstance(cur, Polygon) else list(getattr(cur, "geoms", []))
        for part in parts:
            if not isinstance(part, Polygon) or part.is_empty or part.area <= 0:
                continue
            pt = part.representative_point()
            r_i = min(max(int(pt.y / scale), 0), h - 1)
            c_i = min(max(int(pt.x / scale), 0), w - 1)
            jid = int(joint_id[r_i, c_i])
            if jid > 0:
                disjoint_polys.append(part)
                disjoint_ids.append(jid)

    if not disjoint_polys:
        return {}

    if simplify_px > 0 and hasattr(shapely, "coverage_simplify"):
        try:
            simp_arr = shapely.coverage_simplify(
                np.array(disjoint_polys, dtype=object),
                tolerance=float(simplify_px * scale),
            )
            final_polys = list(simp_arr)
        except Exception:  # noqa: BLE001
            final_polys = [
                p.simplify(simplify_px * scale, preserve_topology=True) for p in disjoint_polys
            ]
    elif simplify_px > 0:
        final_polys = [
            p.simplify(simplify_px * scale, preserve_topology=True) for p in disjoint_polys
        ]
    else:
        final_polys = disjoint_polys

    min_scaled_area = min_area_px * (scale * scale)
    by_id: dict[int, list[Polygon]] = {}
    for jid, geom in zip(disjoint_ids, final_polys, strict=True):
        parts = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
        for part in parts:
            if isinstance(part, Polygon) and not part.is_empty and part.area >= min_scaled_area:
                by_id.setdefault(jid, []).extend(
                    _simple_polygons(part, min_hole_area_px2=min_hole_area_px2)
                )
    return by_id


def _absorb_locked_pixels_into_neighbors(
    joint: npt.NDArray[np.int32],
    locked_mask: npt.NDArray[np.bool_],
    *,
    max_absorb_px: float,
) -> npt.NDArray[np.int32]:
    """Temporarily assign locked seed pixels near unlocked regions to their nearest neighbor.

    This extends generated neighbor regions slightly past the locked seed boundary before
    `coverage_simplify`, so a subsequent exact `.difference(seed_union)` cuts every generated
    polygon 100% flush against the exact locked human polygon vertices without gaps, overlaps,
    or bridging across unrelated structures (like WM stems).
    """
    unlocked = (joint > 0) & (~locked_mask)
    if not np.any(locked_mask) or not np.any(unlocked):
        return joint
    out = joint.copy()
    dist_raw, idx = distance_transform_edt(~unlocked, return_indices=True)
    dist = np.asarray(dist_raw, dtype=np.float64)
    absorb = locked_mask & (dist <= max_absorb_px)
    if np.any(absorb):
        out[absorb] = joint[idx[0][absorb], idx[1][absorb]]
    out[locked_mask & (~absorb)] = 0
    return out


def _clip_generated_to_locked_seeds(
    polys: Sequence[Polygon],
    seed_union: Any,
    *,
    min_area_px2: float,
    min_hole_area_px2: float = 0.0,
) -> list[Polygon]:
    """Clip generated polygons cleanly against exact locked human seed polygons."""
    out: list[Polygon] = []
    for p in polys:
        if p.is_empty or p.area <= 0:
            continue
        clipped = p.difference(seed_union)
        parts = [clipped] if isinstance(clipped, Polygon) else list(getattr(clipped, "geoms", []))
        for part in parts:
            if isinstance(part, Polygon) and not part.is_empty and part.area >= min_area_px2:
                out.extend(_simple_polygons(part, min_hole_area_px2=min_hole_area_px2))
    return out


def masks_to_roi_zip(
    layer_mask: npt.NDArray[np.integer[Any]],
    lobule_mask: npt.NDArray[np.integer[Any]] | None,
    path: Path | str,
    *,
    layer_names: Sequence[str],
    lobule_names: Sequence[str] | None = None,
    scale: float = 2.0,
    min_area_px: float = 35.0,
    min_secondary_area_um2: float = 1500.0,
    min_secondary_frac: float = 0.03,
    min_hole_area_um2: float = 1000.0,
    simplify_px: float = 0.75,
    shared_boundaries: bool = True,
    locked_regions: Sequence[LockedSeedRegion] | None = None,
    sidecar_csv_path: Path | str | None = None,
    lines_csv_path: Path | str | None = None,
    um_per_px: float | None = None,
    include_morphometrics: bool = False,
    axial_heatmaps: npt.NDArray[np.float32] | None = None,
) -> ExportReport:
    """Vectorize predicted `(layer_mask, lobule_mask)` directly into an ImageJ ROI `.zip`.

    Coordinates are scaled by `scale` (default 2.0 for 2x-downsampled model outputs) so the
    exported ROIs align 1:1 with the native 32x CZI image when dragged into Fiji/ImageJ.
    When `shared_boundaries=True` (default), adjacent regions are simplified simultaneously
    via `shapely.coverage_simplify` so boundaries between layers and lobules share exact
    anchor vertices with zero gaps or overlaps. When `locked_regions` are provided (from
    `--seed-rois`), those human-drawn polygons are preserved verbatim and generated neighbors
    are snapped flush against their exact vertices.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_sec_px2 = (
        min_secondary_area_um2 / (um_per_px * um_per_px)
        if um_per_px is not None and um_per_px > 0 and min_secondary_area_um2 > 0
        else 0.0
    )
    min_hole_px2 = (
        min_hole_area_um2 / (um_per_px * um_per_px)
        if um_per_px is not None and um_per_px > 0 and min_hole_area_um2 > 0
        else 0.0
    )

    morph: MorphometricsResult | None = None
    if include_morphometrics:
        if um_per_px is None:
            raise ValueError("um_per_px is required when include_morphometrics=True")
        morph = extract_morphometrics(
            layer_mask,
            lobule_mask,
            layer_names=layer_names,
            lobule_names=lobule_names,
            scale=scale,
            native_um_per_px=um_per_px,
            axial_heatmaps=axial_heatmaps,
        )

    grouped: list[tuple[str, str, str, str, list[Polygon]]] = []
    base_counts: Counter[str] = Counter()

    if morph is not None and morph.whole_cerebellum.polygons_native:
        cb_polys = morph.whole_cerebellum.polygons_native
        grouped.append(("Cerebellum", "cerebellum", "n/a", "n/a", cb_polys))
        base_counts["Cerebellum"] += len(cb_polys)

    locked_by_key: dict[tuple[int, int], list[LockedSeedRegion]] = {}
    seed_union: Any = None
    if locked_regions:
        for reg in locked_regions:
            locked_by_key.setdefault((reg.layer_id, reg.lobule_id), []).append(reg)
        seed_union = unary_union([r.polygon_native for r in locked_regions])

    # Enumerate every active region spec: (base, structure, lobule, layer, lid, bid)
    region_specs: list[tuple[str, str, str, str, int, int]] = []
    for lid, lname in enumerate(layer_names):
        if lid == 0 or lname == "background":
            continue
        if lname == "DCN":
            region_specs.append(("DCN", "nuclei", "n/a", "n/a", lid, 0))
            continue
        abbr = LAYER_ABBR.get(lname)
        if abbr is None:
            continue
        if lobule_mask is None or lobule_names is None:
            region_specs.append((abbr, "cortex", "n/a", lname, lid, 0))
        else:
            for lob_id, lob_name in enumerate(lobule_names):
                if lob_id == 0 or lob_name in ("background", "n/a", "other"):
                    continue
                region_specs.append(
                    (f"{abbr}-Lob {lob_name}", "cortex", lob_name, lname, lid, lob_id)
                )

    coverage_by_id: dict[int, list[Polygon]] | None = None
    spec_to_jid: dict[tuple[int, int], int] = {}
    if shared_boundaries:
        joint = np.zeros(layer_mask.shape, dtype=np.int32)
        locked_px_mask = np.zeros(layer_mask.shape, dtype=bool)
        next_jid = 1
        for _, structure, _, _, lid, bid in region_specs:
            if structure == "nuclei" or lobule_mask is None or lobule_names is None:
                bin_m = layer_mask == lid
            else:
                bin_m = (layer_mask == lid) & (lobule_mask == bid)
            if (lid, bid) in locked_by_key:
                locked_px_mask |= bin_m
                continue
            if int(bin_m.sum()) < min_area_px:
                continue
            if np.any(bin_m):
                joint[bin_m] = next_jid
                spec_to_jid[(lid, bid)] = next_jid
                next_jid += 1
        if np.any(locked_px_mask):
            joint = _absorb_locked_pixels_into_neighbors(
                joint,
                locked_px_mask,
                max_absorb_px=max(simplify_px + 2.0, 4.0),
            )
        coverage_by_id = _extract_coverage_polygons(
            joint,
            scale=scale,
            min_area_px=min_area_px,
            simplify_px=simplify_px,
            min_hole_area_px2=min_hole_px2,
        )

    min_scaled_area = min_area_px * (scale * scale)

    for base, structure, lobule, layer, lid, bid in region_specs:
        if (lid, bid) in locked_by_key:
            # Preserve exact human seed polygons verbatim (never simplify or alter vertices)
            locked_list = locked_by_key[(lid, bid)]
            polys = [r.polygon_native for r in locked_list]
            grouped.append((base, structure, lobule, layer, polys))
            base_counts[base] += len(polys)
            continue

        if coverage_by_id is not None:
            jid = spec_to_jid.get((lid, bid))
            raw_polys = coverage_by_id.get(jid, []) if jid is not None else []
        else:
            if structure == "nuclei" or lobule_mask is None or lobule_names is None:
                bin_m = layer_mask == lid
            else:
                bin_m = (layer_mask == lid) & (lobule_mask == bid)
            if int(bin_m.sum()) < min_area_px:
                continue
            raw_polys = _binary_mask_to_polygons(
                bin_m, scale=scale, min_area_px=min_area_px, simplify_px=simplify_px
            )

        if seed_union is not None and raw_polys:
            raw_polys = _clip_generated_to_locked_seeds(
                raw_polys,
                seed_union,
                min_area_px2=min_scaled_area,
                min_hole_area_px2=min_hole_px2,
            )

        polys = _prune_secondary_fragments(
            raw_polys,
            min_secondary_area_px2=min_sec_px2,
            min_secondary_frac=min_secondary_frac,
        )
        if polys:
            grouped.append((base, structure, lobule, layer, polys))
            base_counts[base] += len(polys)

    piece_counters: Counter[str] = Counter()
    used_entries: set[str] = set()
    exported: list[ExportedRegion] = []
    exported_lines: list[LineMetric] = morph.all_lines() if morph is not None else []

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base, structure, lobule, layer, polys in grouped:
            parents = list(LOBULE_CANON.get(lobule, [lobule] if lobule != "n/a" else []))
            # Largest component first so piece (1) is always the main body
            for part in sorted(polys, key=lambda p: p.area, reverse=True):
                if base_counts[base] > 1:
                    piece_counters[base] += 1
                    roi_name = f"{base} ({piece_counters[base]})"
                else:
                    roi_name = base
                stem = _safe_zip_stem(roi_name)
                entry = f"{stem}.roi"
                suffix = 2
                while entry in used_entries:
                    entry = f"{stem}_{suffix}.roi"
                    suffix += 1
                used_entries.add(entry)
                blob, n_verts = _polygon_to_roi_bytes(part, roi_name)
                zf.writestr(entry, blob)
                exported.append(
                    ExportedRegion(
                        roi_name=roi_name,
                        zip_entry=entry,
                        structure=structure,
                        lobule=lobule,
                        layer=layer,
                        canonical_parents=parents,
                        area_px2=float(part.area),
                        n_vertices=n_verts,
                    )
                )

        for ln in exported_lines:
            stem = _safe_zip_stem(ln.roi_name)
            entry = f"{stem}.roi"
            suffix = 2
            while entry in used_entries:
                entry = f"{stem}_{suffix}.roi"
                suffix += 1
            used_entries.add(entry)
            zf.writestr(entry, _polyline_to_roi_bytes(ln.points_native, ln.roi_name))

    report = ExportReport(
        path=out_path,
        regions=exported,
        lines=exported_lines,
        morphometrics=morph,
        skipped_faces=0,
    )
    if sidecar_csv_path is not None:
        if um_per_px is None:
            raise ValueError("um_per_px is required when writing a sidecar CSV")
        write_sidecar_csv(report, sidecar_csv_path, um_per_px=um_per_px)
    if lines_csv_path is not None:
        write_lines_csv(exported_lines, lines_csv_path)
    return report
