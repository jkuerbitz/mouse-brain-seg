"""CLI entrypoint `brainseg-cerebellum` for 32x sagittal cerebellum segmentation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image as PILImage

from mouse_brain_seg import __version__, select_device
from mouse_brain_seg.cerebellum.imagej_roi import ExportReport, masks_to_roi_zip
from mouse_brain_seg.cerebellum.lobule_postproc import fill_tissue_dropout_holes
from mouse_brain_seg.cerebellum.models_arch import (
    LAYER_CLASSES,
    LAYER_PALETTE,
    NUM_LAYER_CLASSES,
    NUM_LOB_CLASSES,
    OUTPUT_LOBULES,
    GlobalLobuleUNet,
    ResUNet2D,
    decode_regime_lobule_map,
    predict_axial_heatmaps,
    predict_full_image,
    predict_lobules,
    predict_lobules_multiscale,
    predict_stage1_probs,
    render_lobule_rgb,
    resize_chw,
    robust_norm,
)
from mouse_brain_seg.cerebellum.morphometrics import MorphometricsResult
from mouse_brain_seg.cerebellum.seed_completion import (
    SeedBundle,
    guide_lobules_with_seeds,
    guide_stage1_with_seeds,
    load_seed_rois,
)
from mouse_brain_seg.io import (
    COUNTERSTAIN,
    antigen_for_channel,
    parse_marker_filename,
    read_channels,
)
from mouse_brain_seg.models import DEFAULT_RELEASE, DEFAULT_REPO, ensure_pipeline_models


def _downsample_block_mean_u16(plane: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return np.asarray(plane, dtype=np.uint16)
    h, w = plane.shape
    h_trim, w_trim = (h // factor) * factor, (w // factor) * factor
    pooled = (
        plane[:h_trim, :w_trim]
        .astype(np.float32)
        .reshape(h_trim // factor, factor, w_trim // factor, factor)
        .mean(axis=(1, 3))
    )
    return np.clip(np.rint(pooled), 0, 65535).astype(np.uint16)


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _load_image(
    path: Path,
    *,
    downsample: int,
    force_dapi_only: bool,
    cb_channel_override: str | None,
    dapi_channel_override: str | None,
    channel_names: list[str] | None,
    um_per_px_override: float | None,
) -> tuple[np.ndarray, bool, float]:
    planes = read_channels(path, channel_names=channel_names, um_per_px_override=um_per_px_override)
    parsed = parse_marker_filename(path.name)
    by_antigen: dict[str, np.ndarray] = {}
    for ch_name, arr in planes.channels.items():
        antigen = antigen_for_channel(ch_name, parsed)
        if antigen is not None:
            by_antigen[antigen] = arr

    if dapi_channel_override is not None:
        want = dapi_channel_override.strip().lower()
        hits = [arr for nm, arr in planes.channels.items() if nm.strip().lower() == want]
        if not hits:
            raise ValueError(
                f"--dapi-channel {dapi_channel_override!r} not in {sorted(planes.channels)}"
            )
        by_antigen[COUNTERSTAIN] = hits[0]

    if cb_channel_override is not None and not force_dapi_only:
        want = cb_channel_override.strip().lower()
        hits = [arr for nm, arr in planes.channels.items() if nm.strip().lower() == want]
        if not hits:
            raise ValueError(
                f"--cb-channel {cb_channel_override!r} not in {sorted(planes.channels)}"
            )
        by_antigen["calbindin"] = hits[0]

    if COUNTERSTAIN not in by_antigen:
        raise ValueError(
            f"DAPI counterstain not found in {sorted(planes.channels)} "
            "(use --dapi-channel to pick explicitly)"
        )

    dapi = _downsample_block_mean_u16(by_antigen[COUNTERSTAIN], downsample)
    has_cb = (not force_dapi_only) and ("calbindin" in by_antigen)
    cb_norm = (
        robust_norm(_downsample_block_mean_u16(by_antigen["calbindin"], downsample))
        if has_cb
        else np.zeros_like(dapi, dtype=np.float32)
    )
    img = np.stack([robust_norm(dapi), cb_norm], axis=0).astype(np.float32)
    return img, has_cb, float(planes.um_per_px)


def _draw_morphometrics_overlay(
    rgb: np.ndarray, morph: MorphometricsResult | None, *, scale: float
) -> np.ndarray:
    if morph is None:
        return rgb
    canvas = rgb.copy()
    inv = 1.0 / scale

    def to_pts(coords: list[tuple[float, float]]) -> np.ndarray:
        return np.round(np.asarray(coords, dtype=np.float32) * inv).astype(np.int32)

    for poly in morph.whole_cerebellum.polygons_native:
        pts = to_pts([(float(x), float(y)) for x, y in poly.exterior.coords])
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 245, 255), thickness=2)
    for ln in morph.pcl_lengths:
        cv2.polylines(
            canvas, [to_pts(ln.points_native)], isClosed=False, color=(255, 230, 50), thickness=2
        )
    for ln in morph.axial_lengths:
        pts = to_pts(ln.points_native)
        cv2.polylines(canvas, [pts], isClosed=False, color=(255, 255, 255), thickness=2)
        cv2.circle(canvas, tuple(int(v) for v in pts[0]), 4, (50, 255, 100), -1)
        cv2.circle(canvas, tuple(int(v) for v in pts[-1]), 4, (255, 255, 255), -1)
    for ln in morph.fissure_curved:
        cv2.polylines(
            canvas, [to_pts(ln.points_native)], isClosed=False, color=(255, 40, 210), thickness=2
        )
    return canvas


def _save_qa_panel(
    out_path: Path,
    img: np.ndarray,
    layer_pred: np.ndarray,
    lob_pred: np.ndarray,
    uncertainty: np.ndarray,
    morph: MorphometricsResult | None,
    *,
    has_cb: bool,
    scale: float,
) -> None:
    d = np.clip(img[0] / 1.1, 0.0, 1.0)
    c = np.clip(img[1] / 1.1, 0.0, 1.0) if has_cb else np.zeros_like(d)
    comp = np.clip(
        np.stack([0.25 * c, 0.85 * c + 0.30 * d, 0.95 * d], axis=-1) * 255.0, 0, 255
    ).astype(np.uint8)
    layer_rgb = LAYER_PALETTE[layer_pred]
    lob_rgb = _draw_morphometrics_overlay(render_lobule_rgb(lob_pred), morph, scale=scale)
    e = np.clip(uncertainty * 1.8, 0.0, 1.0)
    ent_rgb = np.stack(
        [
            np.clip(e * 2.0, 0, 1) * 255,
            np.clip((e - 0.35) * 2.0, 0, 1) * 255,
            np.clip((e - 0.7) * 3.0, 0, 1) * 255,
        ],
        axis=-1,
    ).astype(np.uint8)
    grid = np.concatenate(
        [np.concatenate([comp, layer_rgb], axis=1), np.concatenate([lob_rgb, ent_rgb], axis=1)],
        axis=0,
    )
    im = PILImage.fromarray(grid).resize(
        (grid.shape[1] // 2, grid.shape[0] // 2), PILImage.Resampling.BILINEAR
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "JPEG", quality=85, optimize=True)


def _resolve_seed_zip(seed_arg: Path | None, stem: str) -> Path | None:
    if seed_arg is None:
        return None
    if seed_arg.is_file():
        return seed_arg
    if seed_arg.is_dir():
        matches = sorted(p for p in seed_arg.glob("*.zip") if p.stem.startswith(stem))
        return matches[0] if matches else None
    raise FileNotFoundError(f"--seed-rois path does not exist: {seed_arg}")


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


def _summary_row(
    stem: str,
    mode: str,
    pred_regime: str,
    p_hemi: float,
    native_um_per_px: float,
    report: ExportReport,
) -> dict[str, Any]:
    px2_to_um2 = native_um_per_px * native_um_per_px
    layer_totals: dict[str, float] = defaultdict(float)
    dcn_um2 = 0.0
    for reg in report.regions:
        if reg.structure == "cerebellum":
            continue
        if reg.structure == "nuclei":
            dcn_um2 += reg.area_px2 * px2_to_um2
        elif reg.layer != "n/a":
            layer_totals[reg.layer] += reg.area_px2 * px2_to_um2
    row: dict[str, Any] = {
        "section": stem,
        "mode": mode,
        "pred_regime": pred_regime,
        "p_hemisphere": round(p_hemi, 4),
        "native_um_per_px": round(native_um_per_px, 4),
        "n_area_rois": len(report.regions),
        "n_line_rois": len(report.lines),
    }
    if report.morphometrics is not None:
        wc = report.morphometrics.whole_cerebellum
        row["cerebellum_outline_um2"] = round(wc.area_um2, 2)
        row["annotated_plus_dcn_um2"] = round(wc.annotated_plus_dcn_area_um2, 2)
    row["dcn_um2"] = round(dcn_um2, 2)
    for lname in ("molecular", "purkinje", "granular", "white_matter"):
        row[f"{lname}_um2"] = round(layer_totals.get(lname, 0.0), 2)
    for ln in report.lines:
        col = f"{ln.kind}_{ln.target}_um"
        row[col] = round(float(row.get(col, 0.0)) + ln.length_um, 2)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="brainseg-cerebellum",
        description=(
            "Segment 32x sagittal mouse cerebellum sections into editable ImageJ layer x lobule "
            "polygons, PCL/axial/fissure polylines, CSV summaries, and QA previews."
        ),
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Input 32x .czi/.tif file, folder of images, or .txt list of image paths.",
    )
    ap.add_argument("--out-dir", "-o", type=Path, required=True, help="Output directory.")
    ap.add_argument(
        "--glob", type=str, default=None, help="Filename pattern when --input is a dir."
    )
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirectories.")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N files (0 = all).")
    ap.add_argument("--dapi-only", action="store_true", help="Ignore Calbindin and run DAPI-only.")
    ap.add_argument(
        "--cb-channel",
        type=str,
        default=None,
        help="Explicit Calbindin channel name (e.g. 'FITC' for 4-channel CZIs where FITC is Calbindin).",
    )
    ap.add_argument("--dapi-channel", type=str, default=None, help="Explicit DAPI channel name.")
    ap.add_argument(
        "--channel-names",
        type=str,
        default=None,
        help="Comma-separated channel names for unlabelled TIFFs.",
    )
    ap.add_argument(
        "--um-per-px", type=float, default=None, help="Native um/px override for TIFFs."
    )
    ap.add_argument("--regime", choices=("auto", "vermis", "hemisphere"), default="auto")
    ap.add_argument(
        "--seed-rois",
        type=Path,
        default=None,
        help="Optional human seed ROI .zip (or folder of .zips) to lock and guide completion.",
    )
    ap.add_argument(
        "--simplify-px",
        type=float,
        default=4.5,
        help="Shared-boundary polygon simplification tolerance in 2x px (default: 4.5 ~ 12.8 um).",
    )
    ap.add_argument("--min-area-px", type=float, default=35.0)
    ap.add_argument("--downsample", type=int, default=2)
    ap.add_argument(
        "--no-tta", action="store_true", help="Disable test-time flip/scale augmentation."
    )
    ap.add_argument(
        "--no-auto-fuse", action="store_true", help="Disable shallow-cut I/II/III fusion."
    )
    ap.add_argument("--no-fill-holes", action="store_true", help="Disable dropout-hole infill.")
    ap.add_argument(
        "--no-morphometrics", action="store_true", help="Skip line ROIs & whole outline."
    )
    ap.add_argument("--no-qa", action="store_true", help="Skip saving QA preview JPEGs.")
    ap.add_argument(
        "--blind", action="store_true", help="Use content-hash output names + blinding_key.csv."
    )
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--release", default=DEFAULT_RELEASE, help="Model release tag.")
    ap.add_argument("--models-dir", type=Path, default=None, help="Local folder with .pt weights.")
    ap.add_argument("--layer-ckpt", type=Path, default=None)
    ap.add_argument("--lobule-ckpt", type=Path, default=None)
    ap.add_argument("--axial-ckpt", type=Path, default=None)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    args = ap.parse_args()

    inputs = _collect_inputs(args.input, pattern=args.glob, recursive=args.recursive)
    if args.limit > 0:
        inputs = inputs[: args.limit]
    if not inputs:
        raise SystemExit(f"No matching image files found under {args.input}")

    device = select_device(args.device)
    if args.layer_ckpt and args.lobule_ckpt and args.axial_ckpt:
        l_path, lob_path, ax_path = args.layer_ckpt, args.lobule_ckpt, args.axial_ckpt
    else:
        paths = ensure_pipeline_models(
            "cerebellum", release=args.release, models_dir=args.models_dir, repo=args.repo
        )
        l_path = args.layer_ckpt or paths["cbm_stage1_layers"]
        lob_path = args.lobule_ckpt or paths["cbm_stage2_lobules"]
        ax_path = args.axial_ckpt or paths["cbm_stage2b_axial"]

    print(f"Device: {device} | Release: {args.release} | Sections: {len(inputs)}", flush=True)
    s1_ckpt = torch.load(l_path, map_location=device, weights_only=False)
    layer_model = ResUNet2D(in_ch=3, num_classes=NUM_LAYER_CLASSES).to(device)
    layer_model.load_state_dict(s1_ckpt["model_state"])
    layer_model.eval()

    s2_ckpt = torch.load(lob_path, map_location=device, weights_only=False)
    lob_h, lob_w = int(s2_ckpt["height"]), int(s2_ckpt["width"])
    lob_model = GlobalLobuleUNet(in_ch=9, num_classes=NUM_LOB_CLASSES).to(device)
    lob_model.load_state_dict(s2_ckpt["model_state"])
    lob_model.eval()

    ax_ckpt = torch.load(ax_path, map_location=device, weights_only=False)
    ax_h, ax_w = int(ax_ckpt["height"]), int(ax_ckpt["width"])
    ax_widths = tuple(int(w) for w in ax_ckpt.get("widths", [32, 64, 128, 256, 320]))
    axial_model = ResUNet2D(
        in_ch=int(ax_ckpt.get("in_ch", 23)), num_classes=3, widths=ax_widths
    ).to(device)
    axial_model.load_state_dict(ax_ckpt["model_state"])
    axial_model.eval()

    tta = not args.no_tta
    include_morph = not args.no_morphometrics
    ch_names = [c.strip() for c in args.channel_names.split(",")] if args.channel_names else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    key: list[tuple[str, str]] = []
    t_batch = time.time()

    for idx, src_path in enumerate(inputs, start=1):
        t0 = time.time()
        orig_stem = src_path.stem
        out_stem = f"section-{_sha256_of(src_path)[:12]}" if args.blind else orig_stem
        if args.blind:
            key.append((out_stem, src_path.name))
        try:
            img, has_cb, native_um = _load_image(
                src_path,
                downsample=args.downsample,
                force_dapi_only=args.dapi_only,
                cb_channel_override=args.cb_channel,
                dapi_channel_override=args.dapi_channel,
                channel_names=ch_names,
                um_per_px_override=args.um_per_px,
            )
        except Exception as exc:  # noqa: BLE001
            failed.append({"input": out_stem, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{idx}/{len(inputs)}] SKIP {out_stem}: {exc}", flush=True)
            continue

        layer_pred, layer_ent = predict_full_image(layer_model, img, device, use_cb=has_cb, tta=tta)
        layer_probs = predict_stage1_probs(layer_model, img, device, use_cb=has_cb)

        seed_zip = _resolve_seed_zip(args.seed_rois, orig_stem)
        seeds: SeedBundle | None = None
        if seed_zip is not None:
            seeds = load_seed_rois(
                seed_zip,
                layer_names=LAYER_CLASSES,
                lobule_names=OUTPUT_LOBULES,
                shape_hw=(img.shape[1], img.shape[2]),
                scale=float(args.downsample),
            )
            layer_probs, layer_pred = guide_stage1_with_seeds(layer_probs, layer_pred, seeds)

        img_small = resize_chw(img, lob_h, lob_w)
        probs_small = resize_chw(layer_probs, lob_h, lob_w)
        if tta:
            lob_probs_small, p_hemi = predict_lobules_multiscale(
                lob_model,
                img,
                layer_probs,
                layer_pred,
                lob_h,
                lob_w,
                device,
                use_cb=has_cb,
                tta=True,
            )
        else:
            lob_probs_small, p_hemi = predict_lobules(
                lob_model, img_small, probs_small, device, use_cb=has_cb, tta=False
            )

        p_hemi_eff = (
            0.0 if args.regime == "vermis" else 1.0 if args.regime == "hemisphere" else p_hemi
        )
        work_um = native_um * float(args.downsample)
        lob_pred, pred_regime, lob_ent = decode_regime_lobule_map(
            lob_probs_small,
            p_hemi_eff,
            img.shape[1],
            img.shape[2],
            layer_pred,
            auto_fuse_anterior=not args.no_auto_fuse,
            work_um_per_px=work_um,
        )
        if seeds is not None:
            lob_pred = guide_lobules_with_seeds(lob_pred, layer_pred, seeds, work_um_per_px=work_um)
        if not args.no_fill_holes:
            layer_pred, lob_pred, _ = fill_tissue_dropout_holes(
                layer_pred, lob_pred, work_um_per_px=work_um
            )
        if seeds is not None:
            s_ly, s_lb = seeds.seed_layer_mask > 0, seeds.seed_lobule_mask > 0
            layer_pred[s_ly] = seeds.seed_layer_mask[s_ly]
            lob_pred[s_lb] = seeds.seed_lobule_mask[s_lb]

        axial_hm_full: np.ndarray | None = None
        if include_morph:
            ax_img = img_small if (ax_h == lob_h and ax_w == lob_w) else resize_chw(img, ax_h, ax_w)
            ax_p1 = (
                probs_small
                if (ax_h == lob_h and ax_w == lob_w)
                else resize_chw(layer_probs, ax_h, ax_w)
            )
            ax_p2 = (
                lob_probs_small
                if (ax_h == lob_h and ax_w == lob_w)
                else resize_chw(lob_probs_small, ax_h, ax_w)
            )
            hm_s = predict_axial_heatmaps(
                axial_model, ax_img, ax_p1, ax_p2, device, use_cb=has_cb, tta=tta
            )
            axial_hm_full = np.stack(
                [
                    cv2.resize(
                        hm_s[c], (img.shape[2], img.shape[1]), interpolation=cv2.INTER_LINEAR
                    )
                    for c in range(3)
                ],
                axis=0,
            ).astype(np.float32)

        zip_path = args.out_dir / f"{out_stem}_rois.zip"
        csv_path = args.out_dir / f"{out_stem}_sidecar.csv"
        lines_path = args.out_dir / f"{out_stem}_lines.csv" if include_morph else None
        report = masks_to_roi_zip(
            layer_pred,
            lob_pred,
            zip_path,
            layer_names=LAYER_CLASSES,
            lobule_names=OUTPUT_LOBULES,
            scale=float(args.downsample),
            min_area_px=args.min_area_px,
            simplify_px=args.simplify_px,
            locked_regions=seeds.locked_regions if seeds is not None else None,
            sidecar_csv_path=csv_path,
            lines_csv_path=lines_path,
            um_per_px=native_um,
            include_morphometrics=include_morph,
            axial_heatmaps=axial_hm_full,
        )
        if not args.no_qa:
            _save_qa_panel(
                args.out_dir / f"{out_stem}_qa.jpg",
                img,
                layer_pred,
                lob_pred,
                np.maximum(layer_ent, lob_ent),
                report.morphometrics,
                has_cb=has_cb,
                scale=float(args.downsample),
            )
        mode = "DAPI+CB" if has_cb else "DAPI-only"
        summary_rows.append(_summary_row(out_stem, mode, pred_regime, p_hemi, native_um, report))
        print(
            f"[{idx}/{len(inputs)}] {out_stem} | {mode} | {pred_regime} (p={p_hemi:.2f}) | "
            f"{len(report.regions)} areas, {len(report.lines)} lines | {time.time() - t0:.1f}s",
            flush=True,
        )

    if summary_rows:
        base_cols = [
            "section",
            "mode",
            "pred_regime",
            "p_hemisphere",
            "native_um_per_px",
            "n_area_rois",
            "n_line_rois",
            "cerebellum_outline_um2",
            "annotated_plus_dcn_um2",
            "dcn_um2",
            "molecular_um2",
            "purkinje_um2",
            "granular_um2",
            "white_matter_um2",
        ]
        extra_cols = sorted({k for r in summary_rows for k in r if k not in base_cols})
        fieldnames = [c for c in base_cols if any(c in r for r in summary_rows)] + extra_cols
        with (args.out_dir / "cohort_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(summary_rows)
    if args.blind:
        with (args.out_dir / "blinding_key.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([("code", "input_file"), *key])
    if failed:
        (args.out_dir / "failed_inputs.json").write_text(
            json.dumps(failed, indent=2), encoding="utf-8"
        )
    print(
        f"Done: {len(summary_rows)}/{len(inputs)} ok -> {args.out_dir} ({time.time() - t_batch:.1f}s)"
    )


if __name__ == "__main__":
    main()
