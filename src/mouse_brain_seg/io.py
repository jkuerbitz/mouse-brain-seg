"""Standalone CZI and TIFF microscopy image reader (channel identity by name, real um/px).

Channel identity always comes from acquisition metadata names (never positional index),
and absolute pixel size always comes from acquisition metadata (never a silent default).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

__all__ = [
    "ANTIGEN_ALIASES",
    "COLOUR_CODE_FLUOROPHORE",
    "COUNTERSTAIN",
    "COUNTERSTAIN_FLUOROPHORE",
    "ImagePlanes",
    "MarkerParseFailure",
    "ParsedMarkers",
    "ReaderError",
    "antigen_for_channel",
    "parse_marker_filename",
    "parse_marker_segment",
    "read_channels",
]

COUNTERSTAIN_FLUOROPHORE = "DAPI"
COUNTERSTAIN = "counterstain"

COLOUR_CODE_FLUOROPHORE: dict[str, str] = {
    "R": "Cy3",
    "FR": "Cy5",
    "G": "FITC",
    "IR": "Cy5",
}

ANTIGEN_ALIASES: dict[str, str] = {
    "cb": "calbindin",
    "cbm": "calbindin",
    "calbindin": "calbindin",
    "dapi": "DAPI",
}

_TOKEN_RE = re.compile(r"^([A-Za-z0-9]+)-([A-Za-z0-9]+)$")
_SEGMENT_RE = re.compile(
    r"(?:^|_)(?P<segment>[A-Za-z0-9]+-[A-Za-z0-9]+(?:,[A-Za-z0-9]+-[A-Za-z0-9]+)+)(?:_|$)"
)
_PATH_LIKE_RE = re.compile(r"[A-Za-z]:\\\S*|\\\\\S*|/\S*|\S+\.[A-Za-z]{1,6}\b")


class ReaderError(Exception):
    """A microscopy image could not be decoded into named planes + um/px."""


@dataclass(frozen=True)
class ImagePlanes:
    channels: dict[str, np.ndarray]
    um_per_px: float
    height: int
    width: int

    @property
    def channel_names(self) -> list[str]:
        return list(self.channels)


@dataclass(frozen=True)
class ParsedMarkers:
    segment: str
    antigen_by_fluorophore: dict[str, str]


@dataclass(frozen=True)
class MarkerParseFailure:
    token: str | None
    reason: str

    def __str__(self) -> str:
        return self.reason if self.token is None else f"{self.token!r}: {self.reason}"


def parse_marker_filename(filename: str) -> ParsedMarkers | MarkerParseFailure:
    """Extract the marker segment (e.g. `CB-R,Marker-FR`) from a bare filename."""
    match = _SEGMENT_RE.search(filename)
    if match is None:
        return MarkerParseFailure(token=None, reason="no marker segment found")
    return parse_marker_segment(match.group("segment"))


def parse_marker_segment(segment: str) -> ParsedMarkers | MarkerParseFailure:
    mapping: dict[str, str] = {}
    for pair in segment.split(","):
        match = _TOKEN_RE.match(pair)
        if match is None:
            return MarkerParseFailure(pair, "malformed marker token")
        antigen_token, code = match.groups()
        fluorophore = COLOUR_CODE_FLUOROPHORE.get(code)
        if fluorophore is None:
            return MarkerParseFailure(pair, f"unrecognised colour code {code!r}")
        antigen = ANTIGEN_ALIASES.get(antigen_token.lower(), antigen_token)
        if fluorophore in mapping and mapping[fluorophore] != antigen:
            return MarkerParseFailure(
                pair, f"fluorophore {fluorophore!r} already mapped to a different antigen"
            )
        mapping[fluorophore] = antigen
    return ParsedMarkers(segment=segment, antigen_by_fluorophore=mapping)


def antigen_for_channel(
    channel_name: str, parsed: ParsedMarkers | MarkerParseFailure
) -> str | None:
    norm = channel_name.strip()
    if norm.upper() == COUNTERSTAIN_FLUOROPHORE:
        return COUNTERSTAIN
    if norm.lower() in {"cb", "calbindin"}:
        return "calbindin"
    if isinstance(parsed, MarkerParseFailure):
        return None
    return parsed.antigen_by_fluorophore.get(channel_name)


def _redact(text: str) -> str:
    return _PATH_LIKE_RE.sub("<redacted>", text)


def _read_czi(path: Path) -> tuple[list[np.ndarray], list[str] | None, float | None]:
    try:
        from bioio import BioImage
    except ImportError as exc:
        raise ReaderError(
            "Reading .czi files requires `bioio` and `bioio-czi` (`pip install bioio bioio-czi`)."
        ) from exc

    img = BioImage(path)
    names = [str(n) for n in img.channel_names] if img.channel_names else None
    px = img.physical_pixel_sizes
    um = px.X if px.X is not None else px.Y
    um_per_px = float(um) if um is not None else None
    data = img.get_image_data("CYX", T=0, Z=0)
    arrays = [np.asarray(data[i]) for i in range(data.shape[0])]
    return arrays, names, um_per_px


def _ome_pixels(ome_xml: str) -> dict[str, object] | None:
    parsed = tifffile.xml2dict(ome_xml)
    image = parsed.get("OME", {}).get("Image")
    if isinstance(image, list):
        image = image[0] if image else None
    if not isinstance(image, dict):
        return None
    pixels = image.get("Pixels")
    return pixels if isinstance(pixels, dict) else None


def _read_tiff(path: Path) -> tuple[list[np.ndarray], list[str] | None, float | None]:
    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        array = series.asarray()
        axes = series.axes
        um_per_px: float | None = None
        names: list[str] | None = None
        if tf.is_ome and tf.ome_metadata:
            pixels = _ome_pixels(tf.ome_metadata)
            if pixels is not None:
                size_raw = pixels.get("PhysicalSizeX", pixels.get("PhysicalSizeY"))
                unit = str(
                    pixels.get("PhysicalSizeXUnit", pixels.get("PhysicalSizeYUnit", ""))
                ).lower()
                if isinstance(size_raw, int | float) and unit in {"µm", "um", "micron", "microns"}:
                    um_per_px = float(size_raw)
                ch_raw = pixels.get("Channel")
                ch_list = [ch_raw] if isinstance(ch_raw, dict) else ch_raw
                if isinstance(ch_list, list):
                    raw_names = [c.get("Name") if isinstance(c, dict) else None for c in ch_list]
                    if raw_names and all(n is not None for n in raw_names):
                        names = [str(n) for n in raw_names]
        if um_per_px is None:
            imagej = tf.imagej_metadata or {}
            unit = str(imagej.get("unit", "")).lower()
            res = getattr(tf.pages[0], "resolution", None)
            if unit in {"micron", "microns", "um", "µm"} and res and res[0]:
                um_per_px = 1.0 / float(res[0])

    if "C" not in axes:
        if array.ndim != 2:
            raise ReaderError(f"unsupported TIFF layout axes={axes!r} shape={array.shape!r}")
        return [array], names, um_per_px
    c_i, y_i, x_i = axes.index("C"), axes.index("Y"), axes.index("X")
    others = [i for i in range(array.ndim) if i not in (c_i, y_i, x_i)]
    if any(array.shape[i] != 1 for i in others):
        raise ReaderError(f"unsupported TIFF layout axes={axes!r} shape={array.shape!r}")
    moved = np.moveaxis(array, [c_i, y_i, x_i, *others], list(range(array.ndim)))
    moved = moved.reshape(moved.shape[0], moved.shape[1], moved.shape[2])
    return [moved[i] for i in range(moved.shape[0])], names, um_per_px


def read_channels(
    path: Path | str,
    *,
    channel_names: list[str] | None = None,
    um_per_px_override: float | None = None,
) -> ImagePlanes:
    """Read a CZI or OME/ImageJ TIFF into named 2D arrays plus real `um_per_px`."""
    p = Path(path)
    suffix = p.suffix.lower()
    try:
        if suffix == ".czi":
            arrays, file_names, um = _read_czi(p)
        elif suffix in {".tif", ".tiff"}:
            arrays, file_names, um = _read_tiff(p)
        else:
            raise ReaderError(f"unsupported file suffix {suffix!r}")
    except ReaderError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ReaderError(
            _redact(f"{suffix} decode failed ({type(exc).__name__}: {exc})")
        ) from None

    eff_um = um if um is not None else um_per_px_override
    if eff_um is None:
        raise ReaderError(
            "no pixel size in acquisition metadata (pass --um-per-px only if TIFF lacks metadata)"
        )

    if file_names is not None:
        if channel_names is not None and len(channel_names) != len(file_names):
            raise ReaderError(
                f"file carries {len(file_names)} channels {file_names!r}, "
                f"but {len(channel_names)} names were supplied"
            )
        names = file_names
    elif channel_names is not None:
        if len(channel_names) != len(arrays):
            raise ReaderError(
                f"file has {len(arrays)} channels, but {len(channel_names)} names were supplied"
            )
        names = channel_names
    else:
        raise ReaderError(
            "no channel names in metadata (pass --channel-names for unlabelled TIFFs)"
        )

    h, w = arrays[0].shape if arrays else (0, 0)
    return ImagePlanes(
        channels=dict(zip(names, arrays, strict=True)),
        um_per_px=float(eff_um),
        height=h,
        width=w,
    )
