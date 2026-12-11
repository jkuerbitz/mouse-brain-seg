"""CLI entrypoint `brainseg-wholebrain` for 10x sagittal whole-brain segmentation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import roifile
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from mouse_brain_seg import __version__, select_device
from mouse_brain_seg.io import read_channels
from mouse_brain_seg.models import DEFAULT_RELEASE, DEFAULT_REPO, ensure_pipeline_models
from mouse_brain_seg.wholebrain.finish import finish_prediction
from mouse_brain_seg.wholebrain.labels import DERIVED_REGIONS
from mouse_brain_seg.wholebrain.landmark_model import (
    fuse_landmark_heatmaps,
    load_landmark_checkpoint,
    predict_landmark_heatmaps,
)
from mouse_brain_seg.wholebrain.lines import END_REGION, LINE_OF_END, largest_piece
from mouse_brain_seg.wholebrain.model import load_checkpoint, normalize_dapi, predict_maps
from mouse_brain_seg.wholebrain.outlines import line_roi, outline_polygon, polygon_roi

LINE_ROI: dict[str, tuple[str, tuple[int, int, int]]] = {
    "brain_length": ("Brain Length", (255, 255, 255)),
    "brain_height": ("Brain Height", (255, 160, 0)),
}

ROI_PLAN: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("Forebrain + Midbrain", ("forebrain_midbrain", "ca", "dentate_gyrus", "ventricle"), False),
    ("Hippocampus", ("ca", "dentate_gyrus"), False),
    ("CA1+CA2+CA3", ("ca",), False),
    ("Dentate Gyrus", ("dentate_gyrus",), False),
    ("Ventricle", ("ventricle",), True),
    ("Olfactory Bulb", ("olfactory_bulb",), False),
    ("Cerebellum", ("cerebellum",), False),
)

PALETTE = np.array(
    [
        [0, 0, 0],
        [110, 110, 110],
        [60, 110, 200],
        [240, 200, 40],
        [230, 70, 60],
        [40, 220, 220],
        [200, 90, 220],
        [70, 200, 90],
    ],
    dtype=np.uint8,
)


def _pool_mean(a: np.ndarray, f: int) -> np.ndarray:
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].astype(np.float32).reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def _pieces(mask: np.ndarray, min_px: int) -> list[np.ndarray]:
    lab, n = ndi.label(mask)
    if n == 0:
        return []
    sizes = np.asarray(ndi.sum_labels(mask, lab, index=np.arange(1, n + 1)))
    return [lab == i + 1 for i in np.argsort(-sizes) if sizes[i] >= min_px]


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_inputs(target: Path, *, pattern: str | None, recursive: bool) -> list[Path]:
    if target.is_file():
        if target.suffix.lower() == ".txt":
            return [
                Path(line.strip())
                for line in target.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {target}")
    if pattern:
        found = sorted(target.rglob(pattern) if recursive else target.glob(pattern))
    else:
        it = target.rglob("*") if recursive else target.iterdir()
        found = sorted(
            p for p in it if p.is_file() and p.suffix.lower() in {".czi", ".tif", ".tiff"}
        )
    return [p for p in found if p.is_file()]


def _read_dapi(
    path: Path,
    *,
    dapi_channel: str | None = None,
    channel_names: list[str] | None = None,
    um_per_px: float | None = None,
) -> tuple[np.ndarray, float]:
    planes = read_channels(path, channel_names=channel_names, um_per_px_override=um_per_px)
    if dapi_channel is not None:
        want = dapi_channel.strip().lower()
        hits = [arr for nm, arr in planes.channels.items() if nm.strip().lower() == want]
        if not hits:
            raise ValueError(f"--dapi-channel {dapi_channel!r} not in {sorted(planes.channels)}")
        return hits[0], float(planes.um_per_px)
    dapi = [n for n in planes.channels if "dapi" in n.lower()]
    if len(dapi) != 1:
        raise ValueError(
            f"Expected one DAPI channel, found {sorted(planes.channels)} "
            "(use --dapi-channel to pick explicitly)"
        )
    return planes.channels[dapi[0]], float(planes.um_per_px)


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="brainseg-wholebrain",
        description=(
            "Segment 10x sagittal mouse whole-brain sections (DAPI) into editable ImageJ "
            "polygons, Brain Length/Height lines, QA previews, and areas.csv."
        ),
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Input 10x .czi/.tif file, folder of images, or .txt list of image paths.",
    )
    ap.add_argument(
        "--out-dir",
        "-o",
        type=Path,
        required=True,
        help="Output folder for <stem>_regions.zip, <stem>_qa.jpg, and areas.csv.",
    )
    ap.add_argument(
        "--glob", type=str, default=None, help="Filename pattern when --input is a dir."
    )
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirectories.")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N sections (0 = all).")
    ap.add_argument(
        "--blind",
        action="store_true",
        help="Replace filenames with content-hash codes and write blinding_key.csv (recommended for 10x).",
    )
    ap.add_argument("--dapi-channel", type=str, default=None, help="Explicit DAPI channel name.")
    ap.add_argument(
        "--channel-names",
        type=str,
        default=None,
        help="Comma-separated channel names for unlabelled TIFFs (e.g. 'DAPI,Cy3').",
    )
    ap.add_argument(
        "--um-per-px",
        type=float,
        default=None,
        help="Native um/px override (only used if TIFF metadata lacks pixel size).",
    )
    ap.add_argument("--min-piece-um2", type=float, default=20000.0, help="Drop specks below area.")
    ap.add_argument(
        "--global-weight",
        type=float,
        default=0.50,
        help="Stage 2 global landmark fusion weight (default: 0.50).",
    )
    ap.add_argument("--no-qa", action="store_true", help="Skip saving QA preview JPEGs.")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument(
        "--release", default=DEFAULT_RELEASE, help="Model release tag (default: latest)."
    )
    ap.add_argument("--models-dir", type=Path, default=None, help="Local folder with .pt weights.")
    ap.add_argument("--stage1-ckpt", type=Path, default=None, help="Override Stage 1 .pt path.")
    ap.add_argument("--landmark-ckpt", type=Path, default=None, help="Override Stage 2 .pt path.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo for weight downloads.")
    args = ap.parse_args()

    files = _collect_inputs(args.input, pattern=args.glob, recursive=args.recursive)
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No matching image files found under {args.input}")

    device = select_device(args.device)
    if args.stage1_ckpt is not None and args.landmark_ckpt is not None:
        s1_path, lm_path = args.stage1_ckpt, args.landmark_ckpt
    else:
        paths = ensure_pipeline_models(
            "wholebrain", release=args.release, models_dir=args.models_dir, repo=args.repo
        )
        s1_path = args.stage1_ckpt or paths["wb_stage1_regions"]
        lm_path = args.landmark_ckpt or paths["wb_stage2_landmarks"]

    print(f"Device: {device} | Release: {args.release} | Sections: {len(files)}", flush=True)
    model, ckpt = load_checkpoint(s1_path, device)
    lm_model, lm_ckpt = load_landmark_checkpoint(lm_path, device)
    lm_ends = tuple(lm_ckpt["line_ends"])
    lm_shrink = int(lm_ckpt["shrink"])
    classes: list[str] = ckpt["classes"]
    cid = {n: i for i, n in enumerate(classes)}
    factor = int(ckpt["export_downsample"]) * int(ckpt["shrink"])
    ch_names = [c.strip() for c in args.channel_names.split(",")] if args.channel_names else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    key: list[tuple[str, str]] = []
    t_all = time.time()

    for idx, path in enumerate(files, start=1):
        t0 = time.time()
        shown, stem = path.name, path.stem
        if args.blind:
            stem = "section-" + _sha256_of(path)[:12]
            shown = stem
            key.append((stem, path.name))
        try:
            dapi, um = _read_dapi(
                path,
                dapi_channel=args.dapi_channel,
                channel_names=ch_names,
                um_per_px=args.um_per_px,
            )
        except Exception as exc:  # noqa: BLE001
            rows.append({"file": shown, "status": f"refused: {type(exc).__name__}"})
            print(f"[{idx}/{len(files)}] SKIP ({type(exc).__name__})", flush=True)
            continue

        image = normalize_dapi(_pool_mean(dapi, factor))
        prob, heat = predict_maps(model, image, device)
        ends_use = tuple(ckpt["line_ends"])
        g_heat = predict_landmark_heatmaps(
            lm_model, image, prob, um * factor, device, shrink=lm_shrink
        )
        heat, ends_use = fuse_landmark_heatmaps(
            heat,
            ends_use,
            g_heat,
            lm_ends,
            um_per_px=um * factor,
            global_weight=args.global_weight,
        )
        pred = prob.argmax(axis=0)
        px_mm2 = (um * factor / 1000.0) ** 2
        tissue = largest_piece(pred > 0)
        dropped_mm2 = float(((pred > 0) & ~tissue).sum()) * px_mm2
        done = finish_prediction(np.where(tissue, pred, 0), heat, um * factor, ends_use)
        pred = done.labels
        min_px = max(4, round(args.min_piece_um2 / (um * factor) ** 2))

        row: dict[str, Any] = {
            "file": shown,
            "status": "ok",
            "um_per_px": round(um, 4),
            "mean_confidence": round(float(prob.max(axis=0)[tissue].mean()), 4)
            if tissue.any()
            else 0.0,
            "dropped_tissue_mm2": round(dropped_mm2, 4),
            "closing_line": "straight" if done.closing_line_straight else "as classified",
            "bulb_line": "straight" if done.bulb_line_straight else "as classified",
            **{f"changed_{k}_mm2": round(v * px_mm2, 4) for k, v in done.changed_px.items()},
        }
        for name in classes[1:]:
            row[f"{name}_mm2"] = round(float((pred == cid[name]).sum()) * px_mm2, 4)
        for name, parts in DERIVED_REGIONS.items():
            row[f"{name}_mm2"] = round(sum(row[f"{p}_mm2"] for p in parts), 4)

        rois = []
        corners = 0
        for roi_name, parts, each_piece in ROI_PLAN:
            found = _pieces(np.isin(pred, [cid[p] for p in parts]), min_px)
            for k, piece in enumerate(found if each_piece else found[:1], start=1):
                pts = outline_polygon(piece, um * factor, factor)
                if pts is not None:
                    rois.append(polygon_roi(pts, f"{roi_name} {k}" if each_piece else roi_name))
                    corners += len(pts)

        qa_lines: list[tuple[tuple[float, float], tuple[float, float], tuple[int, int, int]]] = []
        if done.ends is not None:
            ends = done.ends
            for name, (x, y, peak) in ends.items():
                row[f"{name}_peak"] = round(peak, 4)
                region = END_REGION.get(name)
                if region is not None and (pred == cid[region]).any():
                    off = ndi.distance_transform_edt(pred != cid[region])
                    iy = min(max(round(y), 0), pred.shape[0] - 1)
                    ix = min(max(round(x), 0), pred.shape[1] - 1)
                    short = "bulb" if region == "olfactory_bulb" else region
                    row[f"{name}_off_{short}_um"] = round(float(off[iy, ix]) * um * factor, 1)
            for line, (roi_name, colour) in LINE_ROI.items():
                a, b = (ends[n] for n in ends_use if LINE_OF_END[n] == line)
                if a[2] <= 0.0 or b[2] <= 0.0:
                    row[f"{line}_mm"] = ""
                    continue
                x1, y1, x2, y2 = ((v + 0.5) * factor for v in (a[0], a[1], b[0], b[1]))
                row[f"{line}_mm"] = round(float(np.hypot(x2 - x1, y2 - y1)) * um / 1000.0, 4)
                rois.append(line_roi((x1, y1), (x2, y2), roi_name))
                qa_lines.append(((a[0], a[1]), (b[0], b[1]), colour))

        row["outline_corners"] = corners
        zip_path = args.out_dir / f"{stem}_regions.zip"
        zip_path.unlink(missing_ok=True)
        roifile.roiwrite(str(zip_path), rois)

        if not args.no_qa:
            grey = np.stack([(np.clip(image, 0, 1) * 255).astype(np.uint8)] * 3, axis=-1)
            over = (0.55 * grey + 0.45 * PALETTE[pred]).astype(np.uint8)
            over[pred == 0] = grey[pred == 0]
            panel = Image.fromarray(over)
            pen = ImageDraw.Draw(panel)
            for a, b, colour in qa_lines:
                pen.line([a, b], fill=colour, width=2)
            qa_im = Image.fromarray(np.concatenate([grey, np.asarray(panel)], axis=1))
            if qa_im.width > 1600:
                qa_im = qa_im.resize(
                    (1600, round(qa_im.height * 1600 / qa_im.width)), Image.Resampling.LANCZOS
                )
            qa_im.save(args.out_dir / f"{stem}_qa.jpg", "JPEG", quality=85, optimize=True)

        rows.append(row)
        print(
            f"[{idx}/{len(files)}] confidence={row['mean_confidence']:.3f} "
            f"closing={row['closing_line']} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("file", "status"), k))
    with (args.out_dir / "areas.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    if args.blind:
        with (args.out_dir / "blinding_key.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("code", "input_file"), *key])
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"Done: {ok}/{len(rows)} sections -> {args.out_dir} ({time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
