"""Versioned model weight registry and GitHub Releases downloader.

Weights are hosted as release assets on `jkuerbitz/mouse-brain-seg` (never committed to git)
and cached locally under `~/.cache/mouse-brain-seg/<release>/` with SHA-256 verification.

Authentication for private repositories (tried in order):
  1. Local folder override (`--models-dir <dir>` or `BRAINSEG_MODELS_DIR` env var)
  2. GitHub token (`GITHUB_TOKEN` or `GH_TOKEN` env var) via the GitHub Releases API
  3. GitHub CLI (`gh auth token` / `gh release download`) if installed and logged in
  4. Direct public release URL (works automatically once the repository is public)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO = "jkuerbitz/mouse-brain-seg"
DEFAULT_RELEASE = "v0.1.0"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    pipeline: str  # "cerebellum" | "wholebrain"
    filename: str
    sha256: str
    description: str


#: Versioned checkpoint manifests. Updating models means adding a new release tag entry
#: (or bumping `DEFAULT_RELEASE`) so users can upgrade seamlessly or pin an older version.
RELEASES: dict[str, dict[str, ModelSpec]] = {
    "v0.1.0": {
        "cbm_stage1_layers": ModelSpec(
            key="cbm_stage1_layers",
            pipeline="cerebellum",
            filename="cbm_stage1_layers_v0.1.0.pt",
            sha256="bd7df7545b797ba7bdca1fa4137c2bb508bf234ad433e96b35c1336791fc0c9e",
            description="32x Cerebellum Stage 1 Layer U-Net (P21+P14, DAPI+CB or DAPI-only)",
        ),
        "cbm_stage2_lobules": ModelSpec(
            key="cbm_stage2_lobules",
            pipeline="cerebellum",
            filename="cbm_stage2_lobules_v0.1.0.pt",
            sha256="143873208cfb8b2054385219763fb2b9ee2ce6a1c5dd10b286da9365147ca67d",
            description="32x Cerebellum Stage 2 Global Lobule U-Net (v4b, vermis + hemisphere)",
        ),
        "cbm_stage2b_axial": ModelSpec(
            key="cbm_stage2b_axial",
            pipeline="cerebellum",
            filename="cbm_stage2b_axial_v0.1.0.pt",
            sha256="2fb39f21e853f01c8f2e9390fc602fdf809f524ecf4340f6c6d467c3509f890e",
            description="32x Cerebellum Stage 2B Axial Length Keypoint/Spine U-Net (P21+P14)",
        ),
        "wb_stage1_regions": ModelSpec(
            key="wb_stage1_regions",
            pipeline="wholebrain",
            filename="wb_stage1_regions_v0.1.0.pt",
            sha256="d13d8040825137a3be95dd36e10be6eeee6667697fc6d979899a30eb02997a22",
            description="10x Whole-Brain Stage 1 Region U-Net (9.1 um/px)",
        ),
        "wb_stage2_landmarks": ModelSpec(
            key="wb_stage2_landmarks",
            pipeline="wholebrain",
            filename="wb_stage2_landmarks_v0.1.0.pt",
            sha256="a6f47bee2c5ef1b1cad219e4a1d05c278c762c2822f88829b8c2869c12e1dbbc",
            description="10x Whole-Brain Stage 2 Global Landmark U-Net (rear + bulb borders)",
        ),
    },
}


def default_cache_dir(release: str = DEFAULT_RELEASE) -> Path:
    env = os.environ.get("BRAINSEG_CACHE_DIR")
    base = Path(env).expanduser() if env else Path.home() / ".cache" / "mouse-brain-seg"
    return base / release


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_github_token() -> str | None:
    for var in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if shutil.which("gh"):
        try:
            proc = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except OSError:
            pass
    return None


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip GitHub Authorization header when redirecting to signed S3 asset URLs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            for hdr in ("Authorization", "authorization", "Accept", "accept"):
                new_req.remove_header(hdr)
        return new_req


def _download_via_github_api(
    repo: str, release: str, filename: str, dest: Path, token: str
) -> None:
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{release}"
    req = urllib.request.Request(
        api_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "mouse-brain-seg",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    asset = next((a for a in rel.get("assets", []) if a.get("name") == filename), None)
    if asset is None:
        raise FileNotFoundError(f"Asset {filename!r} not found in release {repo}@{release}")
    asset_url = asset["url"]
    dl_req = urllib.request.Request(
        asset_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
            "User-Agent": "mouse-brain-seg",
        },
    )
    opener = urllib.request.build_opener(_StripAuthRedirectHandler())
    tmp = dest.with_suffix(".part")
    with opener.open(dl_req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)


def _download_via_public_url(repo: str, release: str, filename: str, dest: Path) -> None:
    url = f"https://github.com/{repo}/releases/download/{release}/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "mouse-brain-seg"})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)


def ensure_model(
    key: str,
    *,
    release: str = DEFAULT_RELEASE,
    models_dir: Path | None = None,
    repo: str = DEFAULT_REPO,
    verify: bool = True,
) -> Path:
    """Return a verified local path to checkpoint `key`, downloading from GitHub Releases if needed."""
    if release not in RELEASES:
        raise ValueError(f"Unknown model release {release!r}; available: {sorted(RELEASES)}")
    spec = RELEASES[release][key]

    # 1. Explicit local directory override (works offline / manual web download)
    override = models_dir or (
        Path(os.environ["BRAINSEG_MODELS_DIR"]).expanduser()
        if os.environ.get("BRAINSEG_MODELS_DIR")
        else None
    )
    if override is not None:
        for cand in (override / spec.filename, override / f"{key}.pt"):
            if cand.is_file():
                if verify and sha256_file(cand) != spec.sha256:
                    raise RuntimeError(f"SHA-256 mismatch for local model {cand}")
                return cand
        raise FileNotFoundError(
            f"Expected {spec.filename} inside --models-dir {override} (not found)"
        )

    # 2. Local cache hit
    cache_dir = default_cache_dir(release)
    dest = cache_dir / spec.filename
    if dest.is_file():
        if not verify or sha256_file(dest) == spec.sha256:
            return dest
        dest.unlink()  # corrupt/partial cache; re-download

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec.filename} ({repo} @ {release}) -> {dest}", flush=True)
    try:
        _download_via_public_url(repo, release, spec.filename, dest)
    except urllib.error.HTTPError as exc:
        token = _detect_github_token()
        if token and exc.code in (401, 403, 404):
            try:
                _download_via_github_api(repo, release, spec.filename, dest, token)
            except urllib.error.HTTPError as api_exc:
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to download {spec.filename} from {repo}@{release} (HTTP {api_exc.code})."
                ) from api_exc
        else:
            dest.unlink(missing_ok=True)
            hint = (
                "Download the release `.pt` files from GitHub into a local folder "
                "and pass `--models-dir <folder>` to run offline."
            )
            raise RuntimeError(
                f"Failed to download {spec.filename} from {repo}@{release} (HTTP {exc.code}). {hint}"
            ) from exc

    if verify:
        got = sha256_file(dest)
        if got != spec.sha256:
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 verification failed for {spec.filename}: expected {spec.sha256}, got {got}"
            )
    return dest


def ensure_pipeline_models(
    pipeline: str,
    *,
    release: str = DEFAULT_RELEASE,
    models_dir: Path | None = None,
    repo: str = DEFAULT_REPO,
) -> dict[str, Path]:
    """Ensure all checkpoints for `'cerebellum'`, `'wholebrain'`, or `'all'` are cached locally."""
    specs = RELEASES[release]
    wanted = [k for k, s in specs.items() if pipeline == "all" or s.pipeline == pipeline]
    return {k: ensure_model(k, release=release, models_dir=models_dir, repo=repo) for k in wanted}


def cli_main() -> None:
    ap = argparse.ArgumentParser(
        prog="brainseg-models",
        description="Inspect or pre-download versioned model weights from GitHub Releases.",
    )
    ap.add_argument(
        "action",
        choices=("status", "download"),
        default="status",
        nargs="?",
        help="'status' checks cached models; 'download' fetches missing weights.",
    )
    ap.add_argument(
        "--pipeline",
        choices=("all", "cerebellum", "wholebrain"),
        default="all",
    )
    ap.add_argument("--release", default=DEFAULT_RELEASE, choices=sorted(RELEASES))
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    args = ap.parse_args()

    if args.action == "download":
        paths = ensure_pipeline_models(
            args.pipeline, release=args.release, models_dir=args.models_dir, repo=args.repo
        )
        for k, p in paths.items():
            print(f"  OK  {k:22s} -> {p}")
        return

    cache_dir = default_cache_dir(args.release)
    print(f"Release: {args.release}  |  Cache: {cache_dir}")
    for key, spec in RELEASES[args.release].items():
        if args.pipeline != "all" and spec.pipeline != args.pipeline:
            continue
        p = cache_dir / spec.filename
        state = "CACHED" if p.is_file() else "not downloaded"
        print(f"  [{state:14s}] {key:22s} ({spec.pipeline:10s})  {spec.description}")


if __name__ == "__main__":
    cli_main()
