"""From the classifier's raw label map to the one that is measured: the single assembly.

Scoring (`train.py`, `score.py`) and prediction (`predict.py`) both call
`finish_prediction`, so what is scored is what is written. The steps, in order, and why in
that order:

1. `specks.absorb_small_pieces` -- flecks first, so none of them seeds a later step;
2. `cavities.fill_enclosed_ventricle` -- the empty middle of a ventricle;
3. `lines.find_line_ends` -- the four line ends, read against the regions as they now are;
4. `closing_line.straighten_from_line_ends` -- the straight border against the brainstem,
   drawn between two of those ends;
5. `closing_line.clear_forebrain_behind_line_ends` -- forebrain cut off from the main piece
   behind that border becomes unoutlined tissue. Only when step 4 drew the border: without
   it there is no line to be behind;
6. `closing_line.fill_forebrain_in_front_of_line_ends` -- unoutlined tissue in front of
   that border becomes forebrain + midbrain. Same condition;
7. `bulb_line.straighten_bulb_line` -- the ruled stretch of the border between olfactory
   bulb and forebrain, drawn between its own two ends. A checkpoint that was not taught
   those two ends skips this step and says so.

The line ends are not re-read after steps 4 to 7: they are what the borders were drawn from.
A checkpoint without the line-end head stops after step 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mouse_brain_seg.wholebrain.bulb_line import straighten_bulb_line
from mouse_brain_seg.wholebrain.cavities import fill_enclosed_ventricle
from mouse_brain_seg.wholebrain.closing_line import (
    clear_forebrain_behind_line_ends,
    fill_forebrain_in_front_of_line_ends,
    straighten_from_line_ends,
)
from mouse_brain_seg.wholebrain.lines import LINE_ENDS, find_line_ends
from mouse_brain_seg.wholebrain.specks import absorb_small_pieces

__all__ = ["Finished", "finish_prediction"]


@dataclass(frozen=True)
class Finished:
    labels: NDArray[np.integer]
    #: name -> (x, y, peak) from `find_line_ends`; None without a line-end head.
    ends: dict[str, tuple[float, float, float]] | None
    #: Whether the brainstem border was redrawn straight (False: the classifier's own border).
    closing_line_straight: bool
    #: Whether the ruled stretch of the bulb's border was redrawn straight.
    bulb_line_straight: bool
    #: Pixels each step changed, for a human to judge whether a section needs a look.
    changed_px: dict[str, int]


def finish_prediction(
    labels: NDArray[np.integer],
    heat: NDArray[np.floating] | None,
    um_per_px: float,
    line_ends: tuple[str, ...] = LINE_ENDS,
) -> Finished:
    changed: dict[str, int] = {}
    tidy = absorb_small_pieces(labels, um_per_px)
    changed["flecks"] = int((tidy != labels).sum())
    filled = fill_enclosed_ventricle(tidy, um_per_px)
    changed["ventricle_fill"] = int((filled != tidy).sum())
    if heat is None or not line_ends:
        return Finished(filled, None, False, False, changed)
    ends = find_line_ends(heat, filled, um_per_px, line_ends)
    closed, straight = straighten_from_line_ends(filled, ends, um_per_px)
    changed["closing_line"] = int((closed != filled).sum())
    cleared = clear_forebrain_behind_line_ends(closed, ends) if straight else closed
    changed["behind_line"] = int((cleared != closed).sum())
    fronted = fill_forebrain_in_front_of_line_ends(cleared, ends) if straight else cleared
    changed["in_front_of_line"] = int((fronted != cleared).sum())
    ruled, bulb_straight = straighten_bulb_line(fronted, ends, um_per_px)
    changed["bulb_line"] = int((ruled != fronted).sum())
    return Finished(ruled, ends, straight, bulb_straight, changed)
