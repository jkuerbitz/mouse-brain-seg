# mouse-brain-seg

Automated segmentation for sagittal mouse brain fluorescence microscopy, exporting native **ImageJ / Fiji ROI Manager `.zip` files**, calibrated measurements (`.csv`), and quick-look **QA previews (`.jpg`)**.

Includes two ready-to-run command-line tools:

1. **`brainseg-wholebrain`** — **10x sagittal whole-brain** (DAPI): segments `Forebrain + Midbrain`, `Hippocampus`, `CA1+CA2+CA3`, `Dentate Gyrus`, `Ventricle`, `Olfactory Bulb`, and `Cerebellum`, plus `Brain Length` and `Brain Height` lines.
2. **`brainseg-cerebellum`** — **32x sagittal cerebellum** (DAPI + Calbindin, or DAPI-only): segments layers (`MCL`, `PCL`, `GCL`, `WM`, `DCN`) × lobules (I–X vermis or hemisphere), plus `Length-PCL`, `Length-Lob`, fissure depths, and whole-cerebellum outline. Supports **seed-guided completion** from partial human PCL annotations.

---

## Hardware Requirements & Speed

You **do not** need a GPU or administrator privileges to install or run these models—any modern Windows, macOS, or Linux laptop/workstation works. A GPU simply makes large batches faster.

| Pipeline | Typical CPU speed | Typical GPU speed (RTX 3060) | RAM needed | Model download size |
| :--- | :---: | :---: | :---: | :---: |
| **`brainseg-wholebrain`** (10x) | ~15 sec / section | ~3 sec / section | 4 GB | 84 MB (2 files) |
| **`brainseg-cerebellum`** (32x) | ~45 sec / section | ~5 sec / section | 6 GB | 121 MB (3 files) |

* **Hardware auto-detection (`--device auto`):** Automatically uses NVIDIA CUDA (`cuda`), Apple Silicon GPU (`mps`), or CPU (`cpu`).
* **Automatic weight caching:** Model checkpoints are hosted on GitHub Releases and download automatically once on first run into `~/.cache/mouse-brain-seg/<release>/` with SHA-256 verification.

---

## Installation

No `git`, `gh`, GitHub account, or administrator privileges are required.

> **Windows tip:** Open **Miniconda Prompt** or **Anaconda Prompt** from the Start menu (recommended over PowerShell on institutional workstations, where PowerShell may block Conda's `profile.ps1` script).

### 1. Create a clean Python environment (Python 3.10–3.12)

```bash
conda create -n brainseg python=3.11 -y
conda activate brainseg
```

*(Optional — NVIDIA GPU users on Windows/Linux: install CUDA-enabled PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/), e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu124`, before Step 2.)*

### 2. Install `mouse-brain-seg`

```bash
pip install https://github.com/jkuerbitz/mouse-brain-seg/archive/refs/heads/main.zip
```

*(If you have `git` installed, `pip install git+https://github.com/jkuerbitz/mouse-brain-seg.git` also works.)*

### 3. Verify & pre-download model weights (optional)

Weights download automatically the first time you run either tool, or you can pre-fetch them now:

```bash
brainseg-models status
brainseg-models download            # downloads all 5 checkpoints (~205 MB total)
# Or download only one pipeline:
brainseg-models download --pipeline wholebrain
brainseg-models download --pipeline cerebellum
```

> **Offline / Air-gapped computers:** Download the `.pt` files from the GitHub **Releases** page into a local folder (e.g., `brainseg_models/`) and pass `--models-dir brainseg_models` (or set `BRAINSEG_MODELS_DIR=brainseg_models`).

### Upgrading to future model versions

Whenever a new model release is published on GitHub:

```bash
conda activate brainseg
pip install --upgrade --force-reinstall --no-deps https://github.com/jkuerbitz/mouse-brain-seg/archive/refs/heads/main.zip
```

The next run will automatically download and verify the new release's weights.

---

## Pipeline 1: 10x Whole-Brain Segmentation (`brainseg-wholebrain`)

Segments sagittal 10x mouse brain sections using the **DAPI** channel.

### Quick Start

```bash
# Single .czi file
brainseg-wholebrain -i path/to/section.czi -o outputs/wholebrain

# Entire folder of .czi files with blinded output names (RECOMMENDED for cohorts)
brainseg-wholebrain -i path/to/10x_folder -o outputs/cohort_wb --blind

# Recursive folder search matching a pattern
brainseg-wholebrain -i path/to/study -o outputs/study_wb --recursive --glob "*10x*.czi" --blind
```

> **Blinding tip:** Whole-brain 10x filenames often contain genotype or animal IDs. Pass **`--blind`** so every output `.zip`, `_qa.jpg`, and row in `areas.csv` uses a neutral hash code (e.g., `section-a1b2c3d4e5f6`), with the mapping saved separately in `blinding_key.csv`.

### Inputs

* **Formats:** Zeiss `.czi` or OME-TIFF (preferred — both store channel names and native `µm/px` in metadata, so you **do not** need `--channel-names` or `--um-per-px`), plain `.tif`/`.tiff`, a directory of images, or a `.txt` file containing one image path per line.
* **Channel:** Uses **DAPI** only (auto-detected from metadata; all co-stains such as Calbindin, Foxp2, Parvalbumin, etc. are safely ignored). Override with `--dapi-channel` only if your file uses a non-standard DAPI name. For **plain/unlabelled TIFFs** without channel metadata, pass `--channel-names` in exact TIFF stack order (e.g., `"DAPI,FITC,Cy3"`).
* **Magnification:** Trained on ~10x sagittal sections (~`0.9–1.3 µm/px` native pixel size).

### Parameters

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--input` | *(required)* | Input `.czi`/`.tif` file, folder, or `.txt` list of paths. |
| `-o`, `--out-dir` | *(required)* | Output directory (created automatically). |
| `--blind` | off | Replace output stems with neutral hash codes and write `blinding_key.csv`. |
| `--glob` | all `.czi`/`.tif` | Filename pattern when `--input` is a directory (e.g., `"*10x*.czi"`). |
| `--recursive` | off | Search subdirectories when `--input` is a directory. |
| `--limit` | `0` (all) | Process at most `N` files (useful for a quick test). |
| `--dapi-channel` | auto | Explicit DAPI channel name if metadata uses a non-standard label. |
| `--channel-names` | metadata | **Plain/unlabelled TIFFs only** (not needed for `.czi` or OME-TIFFs, where metadata is read automatically). Comma-separated names in exact TIFF stack order (e.g., `"DAPI,FITC"`). |
| `--um-per-px` | metadata | Native pixel size override (**plain TIFFs only**; `.czi` and OME-TIFFs read this from metadata). |
| `--global-weight` | `0.50` | Fusion weight for the Stage 2 whole-section landmark model (`0.0–1.0`). |
| `--min-piece-um2` | `20000` | Drop isolated island fragments smaller than this area (`µm²`). |
| `--no-qa` | off | Skip writing `_qa.jpg` quick-look images. |
| `--device` | `auto` | Compute device: `auto`, `cuda`, `mps`, or `cpu`. |
| `--release` | `v0.1.0` | Model release tag to use. |
| `--models-dir` | cache | Local folder containing `.pt` weights (offline mode). |

### Outputs

Written into `--out-dir`:

| File | Description |
| :--- | :--- |
| `<stem>_regions.zip` | Native ImageJ ROI Manager archive containing editable polygons (`Forebrain + Midbrain`, `Hippocampus`, `CA1+CA2+CA3`, `Dentate Gyrus`, `Ventricle 1..N`, `Olfactory Bulb`, `Cerebellum`) and measurement lines (`Brain Length`, `Brain Height`). |
| `<stem>_qa.jpg` | Compact side-by-side preview: DAPI (left) and color-coded overlay + length/height lines (right). |
| `areas.csv` | One row per section with calibrated region areas (`*_mm2`, including `forebrain_midbrain_as_drawn_mm2`, `hippocampus_mm2`, `ca_mm2`, `dentate_gyrus_mm2`, `ventricle_mm2`, `olfactory_bulb_mm2`, `cerebellum_mm2`), `brain_length_mm`, `brain_height_mm`, `mean_confidence`, and boundary diagnostics (`closing_line`, `bulb_line`, landmark peaks). |
| `blinding_key.csv` | Created when `--blind` is set: maps each neutral code (`section-xxxxxxxxxxxx`) back to the original filename. |

### Reference Accuracy (`v0.1.0`)

On unseen held-out test sections (16 sections across 4 unseen animals):
* **Forebrain / Midbrain area:** `0.3%` median error (`1.0%` 90th percentile, Dice `0.996`)
* **Cerebellum area:** `0.5%` median error (`1.3%` 90th percentile, Dice `0.994`)
* **Olfactory Bulb area:** `1.0%` median error (`3.8%` 90th percentile, Dice `0.990`)
* **Midbrain–Brainstem border (`height_far_side_end`):** `26 µm` median endpoint error (`0/16` failures)

---

## Pipeline 2: 32x Cerebellum Segmentation (`brainseg-cerebellum`)

Segments sagittal 32x mouse cerebellum sections into layer × lobule polygons (`MCL`, `PCL`, `GCL`, `WM`, `DCN` across vermis lobules I–X or hemisphere lobules) plus axial, PCL, and fissure morphometric lines.

### ⚠️ Important: Channels & Multi-Stain Sections (32x Cerebellum)

The cerebellum model uses **DAPI** + optional **Calbindin (CB)** and ignores all other channels (e.g., Foxp2, Parvalbumin, etc.):

* **`.czi` and OME-TIFF files:** Channel names and pixel size are read automatically from metadata — **do not pass `--channel-names`**.
* **Selecting Calbindin (`--cb-channel`):** If your file uses generic fluorophore names (`DAPI`, `FITC`, `Cy3`, `Cy5`) and does not encode `CB-<color>` in the filename, pass the exact fluorophore channel name for Calbindin—e.g. **`--cb-channel FITC`** (just the metadata channel name, not `CB-FITC`).
* **Sections with other stains (e.g., Foxp2, Parvalbumin):**
  * If **Calbindin is also present**, point `--cb-channel` to the Calbindin fluorophore; other channels are ignored.
  * If **no Calbindin stain is present**, pass **`--dapi-only`** (the model was trained specifically to support DAPI-only mode). **Never** pass a non-Calbindin stain or genotype-dependent marker as `--cb-channel`.
* **Plain/unlabelled TIFFs only:** If a `.tif` lacks channel metadata, pass `--channel-names` in the exact stack order of the file (e.g. `--channel-names "DAPI,CB"` or `--channel-names "DAPI,FITC,Cy3" --cb-channel FITC`).

### Quick Start

```bash
# Standard 32x CZI (auto-detects DAPI + Calbindin)
brainseg-cerebellum -i path/to/cbm_32x.czi -o outputs/cbm

# Multi-channel CZIs where Calbindin is on FITC
brainseg-cerebellum -i path/to/4ch_folder -o outputs/cbm_4ch --cb-channel FITC

# DAPI-only mode (no Calbindin channel)
brainseg-cerebellum -i path/to/dapi_only.czi -o outputs/cbm_dapi --dapi-only

# Seed-guided completion: lock human-traced PCL ROIs and generate the remaining layers/lobules
brainseg-cerebellum -i path/to/section.czi -o outputs/cbm_seeded --cb-channel FITC --seed-rois path/to/pcl_seeds.zip
```

### Parameters

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--input` | *(required)* | Input 32x `.czi`/`.tif` file, folder, or `.txt` list of paths. |
| `-o`, `--out-dir` | *(required)* | Output directory (created automatically). |
| `--cb-channel` | auto | Exact channel name carrying Calbindin in the file metadata (e.g., `FITC` or `Cy3`, not `CB-FITC`). |
| `--dapi-channel` | auto | Explicit DAPI channel name if metadata uses a non-standard label. |
| `--dapi-only` | off | Ignore Calbindin and run in DAPI-only mode (use when sections have no Calbindin stain). |
| `--channel-names` | metadata | **Plain/unlabelled TIFFs only** (not needed for `.czi` or OME-TIFFs). Comma-separated names in exact TIFF stack order (e.g., `"DAPI,CB"`). |
| `--um-per-px` | metadata | Native pixel size override (**plain TIFFs only**; `.czi` and OME-TIFFs read this from metadata). |
| `--regime` | `auto` | Force `vermis` or `hemisphere` lobule naming instead of auto-detecting. |
| `--seed-rois` | none | Human seed ROI `.zip` (or folder of `.zip`s matching image stems) to lock verbatim and guide completion of remaining layers/lobules. |
| `--simplify-px` | `4.5` | Shared-boundary polygon simplification tolerance in 2× pixels (larger = fewer vertices to edit; default `4.5` ≈ `12.8 µm`, keeping adjacent layers gap-free). |
| `--min-area-px` | `35.0` | Minimum polygon area in 2× pixels to keep. |
| `--downsample` | `2` | Working downsample factor (`2` matches training scale ~`2.84 µm/px`). |
| `--no-tta` | off | Disable test-time flip/scale augmentation (faster on CPU, slight accuracy tradeoff). |
| `--no-auto-fuse` | off | Disable automatic shallow-cut fusion of anterior lobules I–III. |
| `--no-fill-holes` | off | Disable automatic infill of small tissue-dropout holes inside layers. |
| `--no-morphometrics` | off | Skip `Length-PCL`, `Length-Lob`, fissure lines, and whole-cerebellum outline. |
| `--no-qa` | off | Skip saving `_qa.jpg` 2×2 preview panels. |
| `--blind` | off | Use neutral hash output stems and write `blinding_key.csv`. |
| `--glob`, `--recursive`, `--limit` | all | Batch file selection controls (same as `brainseg-wholebrain`). |
| `--device` | `auto` | Compute device: `auto`, `cuda`, `mps`, or `cpu`. |
| `--release`, `--models-dir` | `v0.1.0` | Model release tag or offline weights directory. |

### Outputs

Written into `--out-dir`:

| File | Description |
| :--- | :--- |
| `<stem>_rois.zip` | Editable ImageJ ROI Manager archive with gap-free shared-boundary polygons (`MCL-Lob I/II`, `PCL-Lob III`, `GCL-Lob IV/V`, `WM-Lob VI`, `DCN`, `Cerebellum`, etc.) and polylines (`Length-PCL Lob ...`, `Length-Lob ...`, `Fissure ...`). |
| `<stem>_sidecar.csv` | Per-ROI table for that section: ROI name, layer, lobule, structure, pixel area, calibrated `area_um2`, vertex count, and seed/lock flags. |
| `<stem>_lines.csv` | Per-line table for that section: line kind (`length_pcl`, `length_lob`, `fissure`), target lobule/fissure, vertex count, and calibrated `length_um`. |
| `<stem>_qa.jpg` | Compact 2×2 QA panel: DAPI+CB composite (top-left), layer map (top-right), lobule map with axial/PCL lines (bottom-left), and model uncertainty map (bottom-right). |
| `cohort_summary.csv` | One summary row per section across the whole batch (mode, vermis/hemisphere regime, total areas for cerebellum, DCN, molecular, purkinje, granular, white matter, and all line lengths in `µm`). |
| `blinding_key.csv` | Created when `--blind` is set. |
| `failed_inputs.json` | Written only if any input files failed to read, listing the reason without aborting the batch. |

---

## Reviewing & Editing Outputs in ImageJ / Fiji

1. Open your raw `.czi` image in **Fiji** (via Bio-Formats).
2. Drag and drop `<stem>_regions.zip` (10x) or `<stem>_rois.zip` (32x) directly onto the Fiji toolbar to open the **ROI Manager**.
3. Check **Show All** (and optionally **Labels**) in the ROI Manager to inspect every outline and measurement line overlaid on the fluorescence channels.
4. To tweak any ROI: click it in the ROI Manager, drag vertices directly on the image (or redraw it), click **Update**, and save with **More » Save...**.

### Quick QA Checklist

* **10x Whole Brain:** Check the **QA `.jpg`** first — verify the straight closing line at the midbrain–brainstem border and the olfactory bulb border, and glance at very thin ventricle slits if ventricle area is a primary endpoint.
* **32x Cerebellum:** Check the **WM / DCN boundary** on lateral sections and verify anterior lobule splits (I/II vs III). If you prefer tracing the **PCL** first, save your PCL ROIs to a `.zip` and run `brainseg-cerebellum --seed-rois your_pcl_seeds.zip` — your traced PCL ROIs are preserved verbatim and used to guide the MCL, GCL, WM, and length lines.

---

## Managing Model Versions

```bash
# Check which checkpoints are cached locally
brainseg-models status

# Pre-download all checkpoints for the current release
brainseg-models download

# Pin a specific release version for a reproducible study
brainseg-wholebrain -i cohort/ -o out/ --release v0.1.0 --blind
```

Environment variables:
* `BRAINSEG_CACHE_DIR` — override the default cache path (`~/.cache/mouse-brain-seg`).
* `BRAINSEG_MODELS_DIR` — point to a local folder of `.pt` files to run completely offline.

---

## Third-Party Licensing Note

Reading native Zeiss `.czi` microscopy files relies on `bioio-czi` / `aicspylibczi`, which are distributed under the **GNU General Public License v3.0 (GPL-3.0)**. Please keep this in mind if redistributing bundled environments or derivative packages.
