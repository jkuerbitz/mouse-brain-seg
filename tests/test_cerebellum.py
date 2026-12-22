"""Unit tests for 32x cerebellum ROI export and morphometric extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import roifile

from mouse_brain_seg.cerebellum.imagej_roi import masks_to_roi_zip
from mouse_brain_seg.cerebellum.models_arch import LAYER_CLASSES, OUTPUT_LOBULES
from mouse_brain_seg.io import COUNTERSTAIN, MarkerParseFailure, antigen_for_channel


def test_direct_channel_name_antigen_detection() -> None:
    no_fname = MarkerParseFailure(token=None, reason="no marker segment")
    assert antigen_for_channel("DAPI", no_fname) == COUNTERSTAIN
    assert antigen_for_channel("CB", no_fname) == "calbindin"
    assert antigen_for_channel("Calbindin", no_fname) == "calbindin"
    assert antigen_for_channel("FITC", no_fname) is None


def test_masks_to_roi_zip_round_trip_polygons_and_lines(tmp_path: Path) -> None:
    h, w = 160, 160
    layer = np.zeros((h, w), dtype=np.uint8)
    lobule = np.zeros((h, w), dtype=np.uint8)

    # Synthetic single lobule (Lob III = id 2) with stacked ML(1), PCL(2), GCL(3), WM(4)
    lobule[30:130, 40:120] = 2
    layer[30:55, 40:120] = 1  # molecular
    layer[55:65, 40:120] = 2  # purkinje
    layer[65:100, 40:120] = 3  # granular
    layer[100:130, 55:105] = 4  # white_matter

    zip_path = tmp_path / "synthetic_rois.zip"
    sidecar = tmp_path / "synthetic_sidecar.csv"
    lines = tmp_path / "synthetic_lines.csv"

    report = masks_to_roi_zip(
        layer,
        lobule,
        zip_path,
        layer_names=LAYER_CLASSES,
        lobule_names=OUTPUT_LOBULES,
        scale=2.0,
        min_area_px=20.0,
        simplify_px=3.0,
        sidecar_csv_path=sidecar,
        lines_csv_path=lines,
        um_per_px=1.42,
        include_morphometrics=True,
    )

    assert zip_path.is_file()
    assert sidecar.is_file()
    assert lines.is_file()
    assert len(report.regions) >= 4
    rois = roifile.roiread(str(zip_path))
    names = {r.name for r in rois}
    assert any("MCL" in n for n in names)
    assert any("PCL" in n for n in names)
    assert any("GCL" in n for n in names)
    assert any("WM" in n for n in names)
    assert "Cerebellum" in names
