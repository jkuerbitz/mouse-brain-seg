"""Normalise ImageJ ROI names into label tuples.

Spec: ``docs/specs/roi-label-grammar.md``.

**Table-driven, never fuzzy.** Every token is matched against an explicit alias
table. Edit-distance matching is deliberately not used: silently resolving an
unrecognised token by similarity is one bad guess away from inventing a
phenotype. Unknown tokens produce a :class:`ParseFailure` carrying the raw string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "Layer",
    "Measure",
    "ParseFailure",
    "ParsedLabel",
    "Structure",
    "parse_roi_label",
]


class Layer(StrEnum):
    GRANULAR = "granular"
    MOLECULAR = "molecular"
    PURKINJE = "purkinje"
    WHITE_MATTER = "white_matter"


class Measure(StrEnum):
    AREA = "area"
    LENGTH = "length"


class Structure(StrEnum):
    CORTEX = "cortex"
    NUCLEI = "nuclei"


# --- alias tables ------------------------------------------------------------

LAYER_ALIASES: dict[str, Layer] = {
    "gcl": Layer.GRANULAR,
    "glc": Layer.GRANULAR,  # transposed
    "mcl": Layer.MOLECULAR,
    "mlc": Layer.MOLECULAR,
    "pcl": Layer.PURKINJE,
    "plc": Layer.PURKINJE,
    "wm": Layer.WHITE_MATTER,
    "mw": Layer.WHITE_MATTER,  # transposed
    "pc": Layer.PURKINJE,  # "PC Length - Lob VI", parallel to "PCL Length-Lob VI"
}

LENGTH_ALIASES = {"length", "lenght", "legnth", "lengh", "lenth"}

LOB_ALIASES = {"lob", "lov", "lb", "lobule"}

NUCLEI_ALIASES = {"dcn", "dc nuclei", "dcn area", "dc nuclei area", "dcnarea"}

#: Fusions map to their canonical parents. An unfused lobule is its own parent.
LOBULE_CANON: dict[str, list[str]] = {
    "I/II": ["I", "II"],
    "I/II/III": ["I", "II", "III"],
    "IV/V": ["IV", "V"],
    "ABL/ADL": ["ABL", "ADL"],
    "CEN/POS": ["CEN", "POS"],
    "I": ["I"],
    "II": ["II"],
    "III": ["III"],
    "IV": ["IV"],
    "V": ["V"],
    "VI": ["VI"],
    "VII": ["VII"],
    "VIII": ["VIII"],
    "IX": ["IX"],
    "X": ["X"],
    "ABL": ["ABL"],
    "ADL": ["ADL"],
    "CEN": ["CEN"],
    "INF": ["INF"],
    "POS": ["POS"],
}

#: Lobule spellings that are unambiguous case/spacing drift of a canonical value.
LOBULE_ALIASES: dict[str, str] = {k.replace(" ", "").lower(): k for k in LOBULE_CANON}

#: Fusions written with a dash instead of a slash. Same fusion, different separator.
#: Checked BEFORE stripping internal dashes so "I-II" -> "I/II" (not "II") and
#: "I-II-III" -> "I/II/III".
DASH_FUSION_ALIASES: dict[str, str] = {
    "i-ii": "I/II",
    "i-ii-iii": "I/II/III",
    "iv-v": "IV/V",
    "abl-adl": "ABL/ADL",
    "cen-pos": "CEN/POS",
}
LOBULE_ALIASES.update({"ivv": "IV/V", "abladl": "ABL/ADL", "cenpos": "CEN/POS"})

PIECE_RE = re.compile(
    r"""(?:
          \(\s*(?P<paren>\d+|combined)\s*\)?     # (1) (2) (combined) and unclosed "(combined"
        | [-_]\s*(?P<sep>\d+|combined)           # -1  _2  _combined
        | \s+(?P<bare>combined)                  # trailing bare "combined"
    )\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True)
class ParsedLabel:
    raw: str
    structure: Structure
    measure: Measure
    layer: Layer | None = None
    lobule: str | None = None
    piece: str | None = None
    canonical_parents: list[str] | None = None

    @property
    def is_custom(self) -> bool:
        """True when the lobule is a fusion, and therefore not a reference structure."""
        return bool(self.canonical_parents) and len(self.canonical_parents or []) > 1


@dataclass(frozen=True)
class ParseFailure:
    raw: str
    reason: str

    def __str__(self) -> str:
        return f"{self.raw!r}: {self.reason}"


def parse_roi_label(raw: str) -> ParsedLabel | ParseFailure:
    """Parse one ImageJ ROI name. Never raises; unknown tokens fail explicitly."""
    text = raw.strip()
    if not text:
        return ParseFailure(raw, "empty ROI name")
    if text.lower().endswith(".zip"):
        return ParseFailure(raw, "looks like a file name, not an ROI name")

    piece, text = _split_piece(text)

    if (nucleus := _match_nucleus(text)) is not None:
        return ParsedLabel(raw=raw, structure=Structure.NUCLEI, measure=nucleus, piece=piece)

    head, sep, tail = _split_on_lob(text)
    if not sep:
        # A bare layer name is a whole-layer ROI, drawn before the per-lobule
        # protocol was adopted: FSet1_A 1-2 and 1-4 each hold exactly GCL, MCL and
        # PCL with 940-2152 vertices spanning the whole cerebellum. Lobule is
        # genuinely not-applicable, not missing.
        if (bare := LAYER_ALIASES.get(text.strip().lower())) is not None:
            return ParsedLabel(
                raw=raw,
                structure=Structure.CORTEX,
                measure=Measure.AREA,
                layer=bare,
                lobule=None,
                piece=piece,
            )
        return ParseFailure(raw, "no 'Lob' token found")

    layer, measure, err = _parse_head(head)
    if err:
        return ParseFailure(raw, err)

    tail_dash = re.sub(r"\s+", "", tail).strip("-_.").lower()
    lobule = DASH_FUSION_ALIASES.get(tail_dash)
    if lobule is None:
        lobule_key = re.sub(r"[\s\-_.]+", "", tail).lower()
        lobule = LOBULE_ALIASES.get(lobule_key)
    if lobule is None:
        return ParseFailure(raw, f"unknown lobule token {tail.strip()!r}")

    return ParsedLabel(
        raw=raw,
        structure=Structure.CORTEX,
        measure=measure,
        layer=layer,
        lobule=lobule,
        piece=piece,
        canonical_parents=list(LOBULE_CANON[lobule]),
    )


def _split_piece(text: str) -> tuple[str | None, str]:
    m = PIECE_RE.search(text)
    if not m:
        return None, text
    value = m.group("paren") or m.group("sep") or m.group("bare")
    return value.lower(), text[: m.start()].rstrip()


def _match_nucleus(text: str) -> Measure | None:
    key = re.sub(r"\s+", " ", text).strip().lower()
    if key in NUCLEI_ALIASES:
        return Measure.AREA
    return None


def _split_on_lob(text: str) -> tuple[str, str, str]:
    """Split around the 'Lob' token, which may be glued to either neighbour."""
    for m in re.finditer(r"[A-Za-z]+", text):
        if m.group(0).lower() in LOB_ALIASES:
            return text[: m.start()], m.group(0), text[m.end() :]
        # "LobVIII": the token starts with an alias and continues into the lobule
        for alias in LOB_ALIASES:
            word = m.group(0).lower()
            if word.startswith(alias) and len(word) > len(alias):
                cut = m.start() + len(alias)
                return text[: m.start()], alias, text[cut:]
    return text, "", ""


def _parse_head(head: str) -> tuple[Layer | None, Measure, str]:
    """Head is the part before 'Lob': an optional layer and an optional 'Length'."""
    tokens = [t for t in re.split(r"[\s\-_.]+", head) if t]
    layer: Layer | None = None
    measure = Measure.AREA
    for token in tokens:
        key = token.lower()
        if key in LAYER_ALIASES:
            if layer is not None:
                return None, measure, f"two layer tokens in {head.strip()!r}"
            layer = LAYER_ALIASES[key]
        elif key in LENGTH_ALIASES:
            measure = Measure.LENGTH
        else:
            return None, measure, f"unknown token {token!r} before 'Lob'"
    return layer, measure, ""
