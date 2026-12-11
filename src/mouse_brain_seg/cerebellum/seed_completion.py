"""Seed-guided partial annotation completion for cerebellar layer & lobule segmentation.

Allows an annotator to draw a sparse subset of ROIs first — for example:
- all `PCL-Lob <X>` ribbons (taking minutes instead of hours), OR
- a subset of fully-edited lobules (e.g. `Lob I/II` and `Lob III`) —

and have the pipeline lock every human-drawn polygon verbatim while using those seeds
to guide Stage 1 (layers), Stage 2 (lobules), and zero-gap shared-boundary ROI export
for all remaining unannotated regions.

Zero PyTorch/OpenCV/GUI dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiPolygon, Polygon
from skimage.draw import polygon as sk_polygon

from mouse_brain_seg.cerebellum.roi_labels import (
    Measure,
    ParsedLabel,
    Structure,
    parse_roi_label,
)

__all__ = [
    "LockedSeedRegion",
    "SeedBundle",
    "guide_lobules_with_seeds",
    "guide_stage1_with_seeds",
    "load_seed_rois",
]


@dataclass(frozen=True)
class LockedSeedRegion:
    """One human-drawn polygon from a seed ROI zip, preserved verbatim in native coords."""

    roi_name: str
    structure: str
    layer: str
    lobule: str
    layer_id: int
    lobule_id: int
    polygon_native: Polygon


@dataclass(frozen=True)
class SeedBundle:
    """Parsed & rasterized human seed annotations ready to guide Stage 1, Stage 2, and export."""

    locked_regions: tuple[LockedSeedRegion, ...]
    seed_layer_mask: npt.NDArray[np.uint8]
    seed_lobule_mask: npt.NDArray[np.uint8]
    seeded_layers_by_lobule: dict[int, set[int]]
    fully_seeded_lobules: frozenset[int]
    has_global_pcl_seed: bool
    has_dcn_seed: bool


def _clean_polygon(pts_native: npt.NDArray[np.floating[Any]]) -> Polygon | None:
    if len(pts_native) < 3:
        return None
    poly = Polygon([(float(x), float(y)) for x, y in pts_native])
    if not poly.is_valid:
        repaired = poly.buffer(0)
        if isinstance(repaired, Polygon):
            poly = repaired
        elif isinstance(repaired, MultiPolygon):
            poly = max(repaired.geoms, key=lambda g: g.area)
        else:
            return None
    return poly if poly.area > 0 else None


def load_seed_rois(
    seed_zip_path: Path | str,
    *,
    layer_names: Sequence[str],
    lobule_names: Sequence[str],
    shape_hw: tuple[int, int],
    scale: float = 2.0,
) -> SeedBundle:
    """Load human-drawn seed ROIs from an ImageJ `.zip` and rasterize at working resolution."""
    import roifile

    h, w = shape_hw
    layer_to_id = {name: i for i, name in enumerate(layer_names)}
    lobule_to_id = {name: i for i, name in enumerate(lobule_names)}
    pcl_id = layer_to_id.get("purkinje", -1)
    ml_id = layer_to_id.get("molecular", -1)
    gcl_id = layer_to_id.get("granular", -1)
    dcn_id = layer_to_id.get("DCN", -1)

    raw_rois = roifile.roiread(Path(seed_zip_path))
    rois = raw_rois if isinstance(raw_rois, list) else [raw_rois]

    locked: list[LockedSeedRegion] = []
    seeded_layers_by_lob: dict[int, set[int]] = defaultdict(set)
    has_dcn = False

    for roi in rois:
        if roi.roitype == roifile.ROI_TYPE.POLYLINE:
            continue
        raw_name = (roi.name or "").strip()
        if not raw_name or raw_name.lower() == "cerebellum":
            continue
        if raw_name.lower().startswith(("fissure ", "length-", "pcl length", "direct ")):
            continue
        parsed = parse_roi_label(raw_name)
        if not isinstance(parsed, ParsedLabel) or parsed.measure is Measure.LENGTH:
            continue

        pts = roi.coordinates()
        if pts is None or len(pts) < 3:
            continue
        poly = _clean_polygon(np.asarray(pts, dtype=np.float64))
        if poly is None:
            continue

        if parsed.structure is Structure.NUCLEI:
            if dcn_id <= 0:
                continue
            has_dcn = True
            locked.append(
                LockedSeedRegion(
                    roi_name="DCN",
                    structure="nuclei",
                    layer="n/a",
                    lobule="n/a",
                    layer_id=dcn_id,
                    lobule_id=0,
                    polygon_native=poly,
                )
            )
            continue

        if parsed.layer is None:
            continue
        lname = parsed.layer.value
        lid = layer_to_id.get(lname, 0)
        lob_name = parsed.lobule or "n/a"
        bid = lobule_to_id.get(lob_name, 0) if lob_name != "n/a" else 0
        if lid <= 0:
            continue
        if bid > 0:
            seeded_layers_by_lob[bid].add(lid)
        locked.append(
            LockedSeedRegion(
                roi_name=raw_name,
                structure="cortex",
                layer=lname,
                lobule=lob_name,
                layer_id=lid,
                lobule_id=bid,
                polygon_native=poly,
            )
        )

    # Rasterize locked regions in canonical layer order (ML -> GCL -> WM -> PCL -> DCN)
    # using pixel-center coordinates `(coord / scale - 0.5)` so raster edges match native coords.
    seed_layer = np.zeros((h, w), dtype=np.uint8)
    seed_lob = np.zeros((h, w), dtype=np.uint8)
    paint_order = {
        layer_to_id.get("molecular", -1): 0,
        layer_to_id.get("granular", -1): 1,
        layer_to_id.get("white_matter", -1): 2,
        layer_to_id.get("purkinje", -1): 3,
        layer_to_id.get("DCN", -1): 4,
    }
    inv_scale = 1.0 / max(scale, 1e-6)
    for reg in sorted(locked, key=lambda r: paint_order.get(r.layer_id, 99)):
        coords = np.asarray(reg.polygon_native.exterior.coords, dtype=np.float64)
        rs = coords[:, 1] * inv_scale - 0.5
        cs = coords[:, 0] * inv_scale - 0.5
        rr, cc = sk_polygon(rs, cs, shape=(h, w))  # type: ignore[no-untyped-call]
        seed_layer[rr, cc] = np.uint8(reg.layer_id)
        if reg.lobule_id > 0:
            seed_lob[rr, cc] = np.uint8(reg.lobule_id)

    pcl_seeded_lobs = [bid for bid, lids in seeded_layers_by_lob.items() if pcl_id in lids]
    fully_seeded = frozenset(
        bid
        for bid, lids in seeded_layers_by_lob.items()
        if ml_id in lids and pcl_id in lids and gcl_id in lids
    )
    # Treat PCL seeds as section-wide whenever the user annotated PCL across >= 4 lobules
    has_global_pcl = len(pcl_seeded_lobs) >= 4

    return SeedBundle(
        locked_regions=tuple(locked),
        seed_layer_mask=seed_layer,
        seed_lobule_mask=seed_lob,
        seeded_layers_by_lobule=dict(seeded_layers_by_lob),
        fully_seeded_lobules=fully_seeded,
        has_global_pcl_seed=has_global_pcl,
        has_dcn_seed=has_dcn,
    )


def guide_stage1_with_seeds(
    layer_probs: npt.NDArray[np.float32],
    layer_pred: npt.NDArray[np.uint8],
    seeds: SeedBundle,
    *,
    pcl_id: int = 2,
    dcn_id: int = 5,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
    """Lock Stage 1 predictions & probabilities to human seed ROIs.

    - Every pixel inside a human seed ROI is locked to that exact layer (`prob = 1.0`).
    - When `has_global_pcl_seed` is True, Stage 1's `PCL` channel is suppressed to `0`
      outside the human `PCL` mask so `ML` and `GCL` snap flush against the human `PCL`
      without leaving gaps or duplicate predicted `PCL` strips.
    - Likewise, when `has_dcn_seed` is True, model `DCN` outside the human `DCN` is suppressed.
    """
    if not seeds.locked_regions:
        return layer_probs, layer_pred

    probs = layer_probs.copy()
    pred = layer_pred.copy()
    seeded_px = seeds.seed_layer_mask > 0

    if seeds.has_global_pcl_seed and 0 < pcl_id < probs.shape[0]:
        outside = ~seeded_px
        probs[pcl_id, outside] = 0.0
        # Re-normalize and re-argmax pixels that previously picked PCL outside human PCL
        was_pcl = outside & (pred == pcl_id)
        if np.any(was_pcl):
            pred[was_pcl] = np.argmax(probs[:, was_pcl], axis=0).astype(np.uint8)

    if seeds.has_dcn_seed and 0 < dcn_id < probs.shape[0]:
        outside = ~seeded_px
        probs[dcn_id, outside] = 0.0
        was_dcn = outside & (pred == dcn_id)
        if np.any(was_dcn):
            pred[was_dcn] = np.argmax(probs[:, was_dcn], axis=0).astype(np.uint8)

    # Lock exact human seed pixels (one-hot probability so Stage 2 sees clean human priors)
    if np.any(seeded_px):
        probs[:, seeded_px] = 0.0
        seed_vals = seeds.seed_layer_mask[seeded_px]
        rows, cols = np.where(seeded_px)
        probs[seed_vals, rows, cols] = 1.0
        pred[seeded_px] = seed_vals

    # Renormalize probability sum defensively
    psum = np.maximum(probs.sum(axis=0, keepdims=True), 1e-6)
    probs = (probs / psum).astype(np.float32)
    return probs, pred


def guide_lobules_with_seeds(
    lob_pred: npt.NDArray[np.uint8],
    layer_pred: npt.NDArray[np.uint8],
    seeds: SeedBundle,
    *,
    ml_id: int = 1,
    dcn_id: int = 5,
    work_um_per_px: float = 2.84,
    ml_snap_radius_um: float = 95.0,
) -> npt.NDArray[np.uint8]:
    """Lock Stage 2 lobule map to human seed ROIs and snap overlying `ML` to seeded `PCL`.

    - Every pixel inside a human lobule seed ROI is locked verbatim.
    - For fully-seeded lobules (e.g., when a colleague finished `Lob I/II` and `Lob III`),
      any predicted pixels of those lobules falling *outside* the human mask are reassigned
      to their nearest unseeded neighbor so no stray fragments appear outside her edits.
    - When `PCL` seeds are present, `ML` pixels lying directly over a human `PCL-Lob <X>`
      that disagree with the nearest seed lobule (and sit farther from their own lobule's
      seed) snap cleanly to the human `PCL`'s lobule.
    """
    if not seeds.locked_regions:
        return lob_pred

    out = lob_pred.copy()
    seed_lob = seeds.seed_lobule_mask
    has_seed_lob = seed_lob > 0
    if not np.any(has_seed_lob):
        return out

    # 1. Suppress stray pixels of fully-seeded lobules outside their human mask
    if seeds.fully_seeded_lobules:
        unseeded_cortex = (layer_pred > 0) & (layer_pred != dcn_id) & (~has_seed_lob)
        valid_other = (
            unseeded_cortex & (~np.isin(out, list(seeds.fully_seeded_lobules))) & (out > 0)
        )
        stray = unseeded_cortex & np.isin(out, list(seeds.fully_seeded_lobules))
        if np.any(stray) and np.any(valid_other):
            _, idx = distance_transform_edt(~valid_other, return_indices=True)
            out[stray] = out[idx[0][stray], idx[1][stray]]

    # 2. Lock exact human seed pixels
    out[has_seed_lob] = seed_lob[has_seed_lob]

    # 3. Snap overlying ML directly adjacent to human PCL seeds when unambiguous
    ml_unseeded = (layer_pred == ml_id) & (~has_seed_lob)
    if seeds.has_global_pcl_seed and np.any(ml_unseeded):
        max_px = max(4.0, ml_snap_radius_um / max(work_um_per_px, 1e-6))
        d_near, idx_near = distance_transform_edt(~has_seed_lob, return_indices=True)
        near_lob = seed_lob[idx_near[0], idx_near[1]]
        disagree = ml_unseeded & (d_near <= max_px) & (near_lob > 0) & (out != near_lob)
        if np.any(disagree):
            # Only snap when much closer to the human seed than to own lobule's human seed
            for lid_val in np.unique(out[disagree]):
                lid = int(lid_val)
                if lid == 0:
                    continue
                sub = disagree & (out == lid)
                own_seed = seed_lob == lid
                if not np.any(own_seed):
                    out[sub] = near_lob[sub]
                else:
                    d_own = np.asarray(distance_transform_edt(~own_seed), dtype=np.float64)
                    snap = sub & (d_own > d_near * 1.45)
                    out[snap] = near_lob[snap]

    # Ensure DCN and background remain lobule 0
    out[(layer_pred == 0) | (layer_pred == dcn_id)] = 0
    return out
