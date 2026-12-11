"""Predicted regions as editable ImageJ polygon and polyline ROIs.

- **Corners that can be dragged.** `roifile.ImagejRoi.frompoints` writes a FREEHAND selection
  by default, which lacks draggable vertex handles in Fiji. Polygons are written as POLYGON
  ROIs and measurement lines as two-point POLYLINE ROIs.
- **Few enough corners to edit.** Traced boundaries are simplified (Douglas-Peucker) with
  tolerance `SIMPLIFY_UM` = 10 um so vertex counts remain compact while enclosed area changes
  stay under 1%. Areas in `areas.csv` are counted directly from classified pixels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon, find_contours

__all__ = ["SIMPLIFY_UM", "line_roi", "outline_polygon", "polygon_roi"]

#: No point of the traced boundary is farther than this from the outline that is written.
SIMPLIFY_UM = 10.0


def outline_polygon(
    piece: NDArray[np.bool_], um_per_px: float, factor: int = 1, simplify_um: float = SIMPLIFY_UM
) -> NDArray[np.float64] | None:
    """The outer boundary of one piece as `(N, 2)` x, y corners, not repeated at the end.

    `piece` is at the resolution the classifier ran at, `um_per_px` its pixel size; the
    corners come back in pixels of the original image, `factor` times finer, with a pixel's
    centre at its index plus one half (ImageJ's convention). No point of the traced boundary
    is farther than `simplify_um` from the result. None if there is no boundary.
    """
    filled = ndi.binary_fill_holes(piece)
    contours = find_contours(np.pad(filled, 1).astype(np.float32), 0.5)  # type: ignore[no-untyped-call]
    if not contours:
        return None
    ring = max(contours, key=len) - 1.0  # undo the padding; (row, col), closed
    ring = approximate_polygon(ring, simplify_um / um_per_px)  # type: ignore[no-untyped-call]
    if len(ring) < 4:  # closed, so three corners is four rows
        return None
    ring = ring[:-1]
    return np.stack([(ring[:, 1] + 0.5) * factor, (ring[:, 0] + 0.5) * factor], axis=1)


def polygon_roi(points: NDArray[np.floating], name: str) -> Any:
    """A POLYGON selection: Fiji shows a handle on every corner."""
    import roifile  # lazy: only the writer needs it

    roi = roifile.ImagejRoi.frompoints(np.asarray(points, dtype=np.float32))
    roi.roitype = roifile.ROI_TYPE.POLYGON
    roi.name = name
    return roi


def line_roi(a: tuple[float, float], b: tuple[float, float], name: str) -> Any:
    """A two-point POLYLINE, which is how the annotators save the measurement lines."""
    import roifile

    roi = roifile.ImagejRoi.frompoints(np.asarray([a, b], dtype=np.float32))
    roi.roitype = roifile.ROI_TYPE.POLYLINE
    roi.name = name
    return roi
