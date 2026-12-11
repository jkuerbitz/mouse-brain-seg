"""Anatomical post-processing for cerebellar lobule masks.

Implements two pure-NumPy/SciPy refinements that mirror how human annotators resolve
ambiguous lobule boundaries without requiring model retraining:

1. **Inner-core tip-spill cleanup (`clean_tip_spills`):**
   Removes small disconnected lobule islands strictly inside `PCL | GCL | WM` (where
   `ML` fissures physically separate adjacent folia), then selectively snaps only `ML`
   pixels that sit clearly on another lobule's crown/wall (farther from their own
   `PCL | GCL` than from the nearest lobule's `PCL | GCL`) while preserving Stage 2's
   learned boundaries along shared fissure midlines.
2. **Automatic anterior fusion (`merge_fused_anterior_lobules`):**
   Checks whether Stage 1's `ML` mask contains an actual fissure separating predicted
   `I/II` and `III`. When no `ML` fissure exists between them (`seam_area < 280 um^2`;
   0 / 87 false merges on P21 separate vermis sections), merges `I/II` + `III` into
   the canonical fused label `I/II/III`.

Zero GUI/PyTorch/OpenCV dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    find_objects,
)
from scipy.ndimage import (
    label as cc_label,
)
from skimage.morphology import disk

__all__ = [
    "clean_tip_spills",
    "fill_tissue_dropout_holes",
    "merge_fused_anterior_lobules",
    "remove_disconnected_islands",
]


def _disk(radius: int) -> npt.NDArray[np.bool_]:
    return np.asarray(disk(max(1, int(radius))), dtype=np.bool_)  # type: ignore[no-untyped-call]


def remove_disconnected_islands(
    lob_map: npt.NDArray[np.uint8],
    active_ids: Sequence[int],
    *,
    max_rel_size: float = 1.0,
) -> npt.NDArray[np.uint8]:
    """Reassign disconnected secondary islands touching another lobule to their neighbor.

    Any secondary connected component of a lobule class whose area is at most
    `max_rel_size` of that lobule's largest component and that touches at least one
    other lobule is reassigned to the touching neighbor with the longest shared border.
    Detached tissue fragments surrounded only by background keep their own label.
    """
    out = lob_map.copy()
    h, w = out.shape
    struct = np.ones((3, 3), dtype=bool)
    for _ in range(2):
        changed = False
        for lid in active_ids:
            mask = out == lid
            if not np.any(mask):
                continue
            labeled, n = cc_label(mask)
            if n <= 1:
                continue
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest_cid = int(np.argmax(counts))
            max_cnt = int(counts[largest_cid])
            slices = find_objects(labeled)
            for cid in range(1, n + 1):
                if cid == largest_cid or counts[cid] > max_rel_size * max_cnt:
                    continue
                sl = slices[cid - 1]
                if sl is None:
                    continue
                r0 = max(0, int(sl[0].start) - 1)
                r1 = min(h, int(sl[0].stop) + 1)
                c0 = max(0, int(sl[1].start) - 1)
                c1 = min(w, int(sl[1].stop) + 1)
                sub_lab = labeled[r0:r1, c0:c1]
                sub_out = out[r0:r1, c0:c1]
                comp = sub_lab == cid
                border = binary_dilation(comp, structure=struct) & (sub_out > 0) & (sub_out != lid)
                if not np.any(border):
                    continue
                best_nbr = int(np.argmax(np.bincount(sub_out[border])))
                sub_out[comp] = np.uint8(best_nbr)
                changed = True
        if not changed:
            break
    return out


def clean_tip_spills(
    lob_map: npt.NDArray[np.uint8],
    layer_mask: npt.NDArray[np.integer[Any]],
    active_ids: Sequence[int],
    *,
    ml_id: int = 1,
    pcl_id: int = 2,
    gcl_id: int = 3,
    wm_id: int = 4,
    work_um_per_px: float = 2.84,
    max_inner_rel: float = 0.20,
    ml_ratio: float = 1.55,
    ml_margin_um: float = 24.0,
    max_ml_thickness_um: float = 110.0,
) -> npt.NDArray[np.uint8]:
    """Eliminate cross-fissure crown tip spills and WM-bridged lobule tails.

    1. Runs `remove_disconnected_islands` inside `PCL | GCL` first (excluding `WM` so a
       secondary cortical tail connected only through a thin central white-matter bridge
       — e.g. a `VI` tail under `IV/V` — is still caught and reassigned cleanly), capped
       at `max_inner_rel` so legitimate split granular banks are never swallowed.
    2. Snaps any `WM` pixels bordering reassigned `PCL | GCL` regions and runs
       `remove_disconnected_islands` on `PCL | GCL | WM`.
    3. Selectively snaps `ML` pixels to their nearest `PCL | GCL` lobule ONLY when
       the nearest `PCL | GCL` is within `max_ml_thickness_um` and either changed in
       Step 1 or sits much closer than the `ML` pixel's own lobule's `PCL | GCL`.
    4. Runs final connected-component island cleanup over the full cortex.
    """
    pcl_gcl = (layer_mask == pcl_id) | (layer_mask == gcl_id)
    wm_mask = layer_mask == wm_id
    inner_mask = pcl_gcl | wm_mask
    ml_mask = layer_mask == ml_id

    raw_pg = np.where(pcl_gcl, lob_map, np.uint8(0))
    pg_lob = remove_disconnected_islands(raw_pg, active_ids, max_rel_size=max_inner_rel)
    wm_lob = np.where(wm_mask, lob_map, np.uint8(0))
    raw_inner = np.where(inner_mask, lob_map, np.uint8(0))
    inner_lob = np.where(pcl_gcl, pg_lob, wm_lob)
    inner_lob = remove_disconnected_islands(inner_lob, active_ids, max_rel_size=max_inner_rel)
    ml_lob = np.where(ml_mask, lob_map, np.uint8(0))

    if np.any(pcl_gcl & (inner_lob > 0)) and (np.any(ml_mask) or np.any(wm_mask)):
        h, w = lob_map.shape
        # Subsample 2x for large images so per-lobule EDT takes ~15 ms total
        stride = 2 if min(h, w) >= 400 else 1
        eff_um = max(work_um_per_px * stride, 1e-6)
        max_ml_px = max(4.0, max_ml_thickness_um / eff_um)
        margin_px = max(2.0, ml_margin_um / eff_um)

        pg_s = (pcl_gcl & (inner_lob > 0))[::stride, ::stride]
        inner_s = inner_lob[::stride, ::stride]
        raw_in_s = raw_inner[::stride, ::stride]
        ml_s = ml_mask[::stride, ::stride]
        wm_s = wm_mask[::stride, ::stride]
        mllob_s = ml_lob[::stride, ::stride]

        if np.any(pg_s):
            edt_res = distance_transform_edt(~pg_s, return_indices=True)
            d_near = np.asarray(edt_res[0], dtype=np.float64)
            idx_near = np.asarray(edt_res[1], dtype=np.intp)
            near_lob_s = inner_s[idx_near[0], idx_near[1]]
            in_range = ml_s & (d_near <= max_ml_px) & (near_lob_s > 0)

            changed_s = (inner_s != raw_in_s) & pg_s
            near_changed_s = changed_s[idx_near[0], idx_near[1]]
            snap_s = in_range & near_changed_s

            # Also snap WM pixels whose nearest PCL|GCL just flipped in Step 1
            wm_snap_s = wm_s & (d_near <= max_ml_px) & (near_lob_s > 0) & near_changed_s
            if np.any(wm_snap_s):
                if stride > 1:
                    ws_full = np.repeat(np.repeat(wm_snap_s, stride, axis=0), stride, axis=1)[
                        :h, :w
                    ]
                    near_full_w = np.repeat(np.repeat(near_lob_s, stride, axis=0), stride, axis=1)[
                        :h, :w
                    ]
                else:
                    ws_full = wm_snap_s
                    near_full_w = near_lob_s
                inner_lob = np.where(wm_mask & ws_full & (near_full_w > 0), near_full_w, inner_lob)

            disagree_s = in_range & (mllob_s != near_lob_s)
            if np.any(disagree_s):
                for lid_val in np.unique(mllob_s[disagree_s]):
                    lid = int(lid_val)
                    if lid == 0:
                        continue
                    sub_d = disagree_s & (mllob_s == lid)
                    own_pg = pg_s & (inner_s == lid)
                    if not np.any(own_pg):
                        snap_s |= sub_d
                        continue
                    d_own = np.asarray(distance_transform_edt(~own_pg), dtype=np.float64)
                    snap_s |= sub_d & (d_own > np.maximum(d_near * ml_ratio, d_near + margin_px))

            if np.any(snap_s):
                if stride > 1:
                    snap_full = np.repeat(np.repeat(snap_s, stride, axis=0), stride, axis=1)[:h, :w]
                    near_full = np.repeat(np.repeat(near_lob_s, stride, axis=0), stride, axis=1)[
                        :h, :w
                    ]
                else:
                    snap_full = snap_s
                    near_full = near_lob_s
                ml_lob = np.where(ml_mask & snap_full & (near_full > 0), near_full, ml_lob)

    out = np.where(inner_mask, inner_lob, np.where(ml_mask, ml_lob, np.uint8(0)))
    return remove_disconnected_islands(out, active_ids, max_rel_size=1.0)


def fill_tissue_dropout_holes(
    layer_mask: npt.NDArray[np.uint8],
    lob_map: npt.NDArray[np.uint8],
    *,
    ml_id: int = 1,
    dcn_id: int = 5,
    work_um_per_px: float = 2.84,
    max_hole_um2: float = 8000.0,
    max_dcn_border_frac: float = 0.25,
    max_fissure_ml_frac: float = 0.80,
    min_second_lob_frac: float = 0.20,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8], int]:
    """Fill strictly enclosed tissue-quality dropout holes from surrounding tissue.

    Assigns each qualifying interior background hole (`area <= max_hole_um2`) to the
    nearest surrounding non-DCN tissue pixel's `(layer, lobule)` so internal staining
    dropouts/pinholes are classified according to the region they occur in and do not
    fragment exported ImageJ polygons.

    Protected regions that are NEVER filled:
    - Open fissures or tears reaching the exterior background (`binary_fill_holes` only
      finds strictly enclosed interior cavities),
    - Large cavities (`> max_hole_um2`) and unannotated deep arbor vitae bordering `DCN`
      (`>= max_dcn_border_frac` of hole perimeter),
    - Pinched-off inter-lobule fissure pockets bordered almost entirely by `ML`
      (`>= max_fissure_ml_frac`) from two or more distinct lobules (`>= min_second_lob_frac`
      each), keeping empty fissure clefts intact for morphometrics.

    Returns `(filled_layer_mask, filled_lob_map, n_holes_filled)`.
    """
    tissue = layer_mask > 0
    if not np.any(tissue):
        return layer_mask, lob_map, 0

    holes = binary_fill_holes(tissue) & (~tissue)
    if not np.any(holes):
        return layer_mask, lob_map, 0

    labeled, n = cc_label(holes)
    if n == 0:
        return layer_mask, lob_map, 0

    um2_per_px = max(work_um_per_px * work_um_per_px, 1e-6)
    max_hole_px = max(1.0, max_hole_um2 / um2_per_px)
    counts = np.bincount(labeled.ravel())
    slices = find_objects(labeled)

    out_layer = layer_mask.copy()
    out_lob = lob_map.copy()
    h_img, w_img = layer_mask.shape
    struct3 = np.ones((3, 3), dtype=bool)
    filled_count = 0

    for cid in range(1, n + 1):
        if int(counts[cid]) > max_hole_px:
            continue
        sl = slices[cid - 1]
        if sl is None:
            continue
        r0 = max(0, int(sl[0].start) - 4)
        r1 = min(h_img, int(sl[0].stop) + 4)
        c0 = max(0, int(sl[1].start) - 4)
        c1 = min(w_img, int(sl[1].stop) + 4)

        sub_hole = labeled[r0:r1, c0:c1] == cid
        sub_layer = out_layer[r0:r1, c0:c1]
        sub_lob = out_lob[r0:r1, c0:c1]
        sub_tissue = sub_layer > 0

        border = binary_dilation(sub_hole, structure=struct3) & sub_tissue
        b_tot = int(border.sum())
        if b_tot == 0:
            continue

        # Guard 1: never fill unannotated deep arbor vitae bordering DCN
        dcn_frac = int((sub_layer[border] == dcn_id).sum()) / b_tot
        if dcn_frac >= max_dcn_border_frac:
            continue

        # Guard 2: never fill pinched-off inter-lobule fissure clefts between ML banks
        ml_frac = int((sub_layer[border] == ml_id).sum()) / b_tot
        if ml_frac >= max_fissure_ml_frac:
            lob_vals = sub_lob[border]
            lob_vals = lob_vals[lob_vals > 0]
            if len(lob_vals) > 0:
                lob_counts = np.sort(np.bincount(lob_vals))[::-1]
                if (
                    len(lob_counts) >= 2
                    and (float(lob_counts[1]) / len(lob_vals)) >= min_second_lob_frac
                ):
                    continue

        # Nearest-neighbor infill from surrounding cortical tissue (excluding DCN if possible)
        src_mask = sub_tissue & (sub_layer != dcn_id)
        if not np.any(src_mask):
            src_mask = sub_tissue
        _, idx = distance_transform_edt(~src_mask, return_indices=True)
        nr = idx[0][sub_hole]
        nc = idx[1][sub_hole]
        sub_layer[sub_hole] = sub_layer[nr, nc]
        sub_lob[sub_hole] = sub_lob[nr, nc]
        filled_count += 1

    return out_layer, out_lob, filled_count


def merge_fused_anterior_lobules(
    lob_map: npt.NDArray[np.uint8],
    layer_mask: npt.NDArray[np.integer[Any]],
    *,
    id_12: int,
    id_3: int,
    id_123: int,
    ml_id: int = 1,
    pcl_id: int = 2,
    gcl_id: int = 3,
    work_um_per_px: float = 2.84,
    min_ml_seam_um2: float = 280.0,
    min_minor_frac: float = 0.10,
    min_fissure_depth_um: float = 95.0,
    min_ml_border_frac: float = 0.25,
) -> tuple[npt.NDArray[np.uint8], bool, float]:
    """Merge predicted `I/II` + `III` into `I/II/III` when fused anatomically.

    Triggers when:
    - `I/II` is present with zero `III` alongside other vermis lobules (single anterior lobe
      where Stage 2 placed all fused mass on `I/II`; `0/87` false triggers on P21 vermis), OR
    - `I/II` and `III` touch in cortex AND any of:
      1. `shared_ml_seam_um2 < min_ml_seam_um2` (no `ML` fissure between them),
      2. one of the two is only a tiny sliver (`< min_minor_frac` of their combined area), or
      3. the `ML` contact stays strictly on the shallow outer pial rim (`max_depth_um <
         min_fissure_depth_um`) while the shared border is mostly direct `PCL|GCL` contact
         (`ml_border_frac < min_ml_border_frac`), indicating an artificial cut across a single
         fused folium (`0/87` false merges on P21 separate vermis, `0/19` on separate P14).

    Returns `(updated_lob_map, was_merged, shared_ml_seam_um2)`.
    """
    m12 = lob_map == id_12
    m3 = lob_map == id_3
    has_12 = bool(np.any(m12))
    has_3 = bool(np.any(m3))
    if has_12 and not has_3:
        has_other = bool(np.any((lob_map > 0) & (lob_map != id_12) & (lob_map != id_123)))
        if has_other:
            out = lob_map.copy()
            out[m12] = np.uint8(id_123)
            return out, True, 0.0
        return lob_map, False, 0.0
    if not (has_12 and has_3):
        return lob_map, False, 0.0

    # Only consider fusion if predicted I/II and III actually touch in cortex
    touch = binary_dilation(m12, structure=np.ones((3, 3), dtype=bool)) & m3
    if not np.any(touch):
        return lob_map, False, 0.0

    ml_mask = layer_mask == ml_id
    ml_12 = m12 & ml_mask
    ml_3 = m3 & ml_mask
    dil_rad = max(2, round(6.0 / max(work_um_per_px, 1e-6)))
    ml_seam = binary_dilation(ml_12, structure=_disk(dil_rad)) & ml_3
    seam_px = int(ml_seam.sum())
    seam_um2 = float(seam_px) * (work_um_per_px * work_um_per_px)

    a12 = int(m12.sum())
    a3 = int(m3.sum())
    minor_frac = min(a12, a3) / max(a12 + a3, 1)

    shallow_artificial_cut = False
    if min_fissure_depth_um > 0 and min_ml_border_frac > 0:
        dil_12 = binary_dilation(m12, structure=_disk(2))
        b_ml = int((dil_12 & m3 & ml_mask).sum())
        b_pg = int((dil_12 & m3 & ((layer_mask == pcl_id) | (layer_mask == gcl_id))).sum())
        ml_border_frac = b_ml / max(b_ml + b_pg, 1)
        if ml_border_frac < min_ml_border_frac:
            tissue = binary_fill_holes(layer_mask > 0)
            env_rad = max(4.0, 75.0 / max(work_um_per_px, 1e-6))
            pad = int(np.ceil(env_rad)) + 2
            t_pad = np.pad(tissue, pad, mode="constant", constant_values=False)
            dilated = np.asarray(distance_transform_edt(~t_pad), dtype=np.float64) <= env_rad
            closed_pad = np.asarray(distance_transform_edt(dilated), dtype=np.float64) > env_rad
            dt_pad = np.asarray(distance_transform_edt(closed_pad), dtype=np.float64)
            dt_env_um = dt_pad[pad:-pad, pad:-pad] * work_um_per_px
            max_depth_um = float(dt_env_um[ml_seam].max()) if np.any(ml_seam) else 0.0
            if max_depth_um < min_fissure_depth_um:
                shallow_artificial_cut = True

    if seam_um2 < min_ml_seam_um2 or minor_frac < min_minor_frac or shallow_artificial_cut:
        out = lob_map.copy()
        out[m12 | m3] = np.uint8(id_123)
        return out, True, seam_um2
    return lob_map, False, seam_um2
