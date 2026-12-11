"""Unit tests for 10x whole-brain inference post-processing and landmark fusion."""

from __future__ import annotations

import numpy as np

from mouse_brain_seg.wholebrain.finish import finish_prediction
from mouse_brain_seg.wholebrain.labels import LEAF_CLASSES
from mouse_brain_seg.wholebrain.landmark_model import fuse_landmark_heatmaps
from mouse_brain_seg.wholebrain.lines import LINE_ENDS

_ID = {n: i for i, n in enumerate(LEAF_CLASSES)}


def test_global_gated_fusion_suppresses_far_local_false_peak() -> None:
    h, w = 100, 140
    local = np.zeros((1, h, w), dtype=np.float32)
    glob = np.zeros((1, h, w), dtype=np.float32)
    # Local has a strong hallucination at (x=10, y=10) and a weaker true peak at (x=100, y=60)
    local[0, 10, 10] = 0.99
    local[0, 60, 100] = 0.55
    # Global clearly identifies the true site near (x=101, y=60)
    glob[0, 60, 101] = 0.85

    fused, ends = fuse_landmark_heatmaps(
        local,
        ("height_far_side_end",),
        glob,
        ("height_far_side_end",),
        um_per_px=10.0,
        global_weight=0.50,
        gate_sigma_um=250.0,
    )
    assert ends == ("height_far_side_end",)
    iy, ix = np.unravel_index(int(np.argmax(fused[0])), (h, w))
    assert abs(ix - 100) <= 2 and abs(iy - 60) <= 2
    assert fused[0, 10, 10] < 0.05


def test_finish_prediction_runs_on_synthetic_sagittal_brain() -> None:
    # Build a synthetic sagittal layout at 50 um/px (width ~10 mm = 200 px, height ~6 mm = 120 px)
    h, w = 120, 200
    um = 50.0
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[35:85, 25:55] = _ID["olfactory_bulb"]
    mask[20:100, 55:130] = _ID["forebrain_midbrain"]
    mask[32:48, 80:105] = _ID["ca"]
    mask[25:70, 130:170] = _ID["cerebellum"]
    mask[70:100, 130:175] = _ID["other_tissue"]

    heat = np.zeros((len(LINE_ENDS), h, w), dtype=np.float32)
    # Place clean landmark peaks
    heat[LINE_ENDS.index("length_bulb_end"), 60, 55] = 0.95
    heat[LINE_ENDS.index("length_cerebellum_end"), 68, 130] = 0.95
    heat[LINE_ENDS.index("height_hippocampus_side_end"), 21, 92] = 0.95
    heat[LINE_ENDS.index("height_far_side_end"), 99, 128] = 0.95

    done = finish_prediction(mask, heat, um, LINE_ENDS)
    assert done.labels.shape == (h, w)
    assert done.ends is not None
    assert done.ends["length_cerebellum_end"][2] > 0.5
    assert done.ends["height_far_side_end"][2] > 0.5
