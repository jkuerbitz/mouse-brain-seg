"""Canonical ROI vocabulary for sagittal 10x whole-brain segmentation.

Leaf classes are mutually exclusive, and derived regions are unions of leaf classes:

    hippocampus          = ca + dentate_gyrus
    forebrain + midbrain = forebrain_midbrain + ca + dentate_gyrus + ventricle

`other_tissue` represents attached hindbrain/brainstem tissue lying outside the annotated
forebrain + midbrain outline, enabling the model to learn the straight closing border.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "DERIVED_REGIONS",
    "IGNORE",
    "LEAF_CLASSES",
    "LINES",
    "LabelMeaning",
    "Role",
    "UnknownLabel",
    "classify_label",
    "normalize_label",
]

LEAF_CLASSES: tuple[str, ...] = (
    "background",
    "other_tissue",
    "forebrain_midbrain",
    "ca",
    "dentate_gyrus",
    "ventricle",
    "olfactory_bulb",
    "cerebellum",
)
#: Mask value for a pixel no loss or score may read.
IGNORE = 255

#: Lab regions that are sums of leaf classes.
DERIVED_REGIONS: dict[str, tuple[str, ...]] = {
    "hippocampus": ("ca", "dentate_gyrus"),
    "forebrain_midbrain_as_drawn": ("forebrain_midbrain", "ca", "dentate_gyrus", "ventricle"),
}
LINES: tuple[str, ...] = ("brain_length", "brain_height")


class Role(Enum):
    #: A filled outline of one leaf class.
    REGION = "region"
    #: A drawn region that is a union of leaf classes; checked, never painted.
    DERIVED = "derived"
    #: A measurement line (`LINES`).
    LINE = "line"
    #: A patch outlined as a fold or exclusion correction; never painted or scored.
    EXCLUDE = "exclude"
    #: Recorded and unused: a perimeter or length traced alongside an area.
    AUXILIARY = "auxiliary"
    #: A real label whose meaning has not been ruled on. The section is held back.
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class LabelMeaning:
    role: Role
    #: A name from `LEAF_CLASSES`, `DERIVED_REGIONS` or `LINES`; `None` for the other roles.
    target: str | None = None


class UnknownLabel(ValueError):
    """An ROI name outside the measured vocabulary. Carries the string verbatim."""

    def __init__(self, raw: str) -> None:
        super().__init__(f"ROI label not in the whole-brain vocabulary: {raw!r}")
        self.raw = raw


def normalize_label(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower())


def _region(target: str, *names: str) -> dict[str, LabelMeaning]:
    return {n: LabelMeaning(Role.REGION, target) for n in names}


def _role(role: Role, *names: str) -> dict[str, LabelMeaning]:
    return {n: LabelMeaning(role) for n in names}


_VOCABULARY: dict[str, LabelMeaning] = {
    **_region(
        "forebrain_midbrain",
        "midbrain+forebrain combined area",
        "midbrain+forebrain area",
        "forebrain + midbrain",
        "midbrain + forebrain",
        "forebrain + mibrain",
        "forebrian+midbrain",
        "forebrain+midbrain",
        "forebrain + midbrain area1",
        "forebrain + midbrain_area 1",
        "forebrian+midbrain area2",
    ),
    **_region("ca", "ca1+ca2+ca3", "ca1+ca+ca3"),
    **_region("dentate_gyrus", "dentate gyrus", "dentate gyrus part 1", "dentate gyrus part 2"),
    **_region(
        "ventricle",
        "ventricles",
        "ventricle",
        "ventricles_new",
        "ventricles1",
        "ventricles2",
        "ventricles3",
    ),
    **_region(
        "olfactory_bulb",
        "olfactory bulb area",
        "olfactory bulb",
        "ofactory bulb",
        "olfactory bulb area2",
        "olfactory bulb_area 1",
        "olfactory bulb_ area1",
        "olfactory bulb 2",
    ),
    **_region(
        "cerebellum",
        "whole cerebellum area",
        "cerebellum",
        "cerebellum area2",
        "cerebellum area3",
        "cerebellum_new",
        "cerebellum_2",
    ),
    "hippocampus": LabelMeaning(Role.DERIVED, "hippocampus"),
    "brain length": LabelMeaning(Role.LINE, "brain_length"),
    "brain height": LabelMeaning(Role.LINE, "brain_height"),
    **_role(
        Role.EXCLUDE,
        "midbrain area that needs to be removed",
        "forebrain + midbrain area to remove",
        "folded tissue - ob area",
        "f + m folded tissue - area",
        "cortext folded tissue (area)",
        "fbrain folded area",
        "forebrain folded tissue",
        "vent folded tissue",
        "midbrain folded tissue - area",
        "cerebellum folded tissue (area)",
        "cerebellum folded tissue - area",
        # Small folded crescent inside forebrain outline.
        "forebrain + midbrain - area",
    ),
    **_role(
        Role.AUXILIARY,
        "ob folded tissue length",
        "f + m folded tissue - perimeter",
        "cortex folded tissue (perimeter)",
        "fbrain folded perim",
        "fbrain folded line",
        "vent folded line",
        "vent top line",
        "midbrain folded tissue - perimeter",
        "cerebellum folded tissue (perimeter)",
        "cerebellum folded tissue - length",
        "dg perim 1",
        "dg perim 2",
        "forebrain + midbrain - perimeter",
        "midbrain+forebrain combined perimeter",
    ),
    **_role(
        Role.AUXILIARY,
        # Auxiliary open lines beside the two main measurement lines (ignored).
        "line 1",
        "line 2",
        "line2",
        "line3",
        "line 1_fmb",
        "ventricles 1",
        "ventricles 2",
        "ventricles 3",
        "ventricles 4",
        "cerebellum_line 1",
        "cerebellum_line 2",
        "cere_line 1",
        "cere_line 2",
        "olf_line 1",
    ),
    **_role(
        Role.UNRESOLVED,
        # closed outlines in that cohort that no ruling reaches yet
        "olfactory bulb_perimiter",
        "ventricle combined",
        "ob combined",
        "forebrain area2",
    ),
}
_NUMBERED_VENTRICLE = re.compile(r"ventricle [1-9]")


def classify_label(raw: str) -> LabelMeaning:
    """The meaning of one ROI name, or `UnknownLabel` quoting it."""
    name = normalize_label(raw)
    if _NUMBERED_VENTRICLE.fullmatch(name):
        return LabelMeaning(Role.REGION, "ventricle")
    meaning = _VOCABULARY.get(name)
    if meaning is None:
        raise UnknownLabel(raw)
    return meaning
