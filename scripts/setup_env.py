#!/usr/bin/env python3
"""
Phase 1 model downloader & <= 20 GB disk budget enforcer for Weakest Soldier.
Checks remote Content-Length before downloading, verifies SHA256/sizes,
and writes output/download_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

MAX_TOTAL_BYTES = 20_000_000_000  # 20 GB hard cap

PROJECT_DIR = Path(__file__).resolve().parent.parent
COMFY_DIR = PROJECT_DIR / "ComfyUI"
CUSTOM_NODES_DIR = COMFY_DIR / "custom_nodes"
MODELS_DIR = COMFY_DIR / "models"
VENV_DIR = PROJECT_DIR / "venv"
DOCS_DIR = PROJECT_DIR / "docs"
OUTPUT_DIR = PROJECT_DIR / "output"
MANIFEST_PATH = OUTPUT_DIR / "download_manifest.json"


ASSETS: list[dict[str, Any]] = [
    {
        "name": "toonyou_beta6.safetensors",
        "category": "checkpoint",
        "urls": [
            "https://huggingface.co/pbxadb/sd1.5-Models/resolve/main/toonyou_beta6.safetensors"
        ],
        "dest": MODELS_DIR / "checkpoints" / "toonyou_beta6.safetensors",
    },
    {
        "name": "animatediff_lightning_4step_comfyui.safetensors",
        "category": "animatediff_model",
        "urls": [
            "https://huggingface.co/ByteDance/AnimateDiff-Lightning/resolve/main/animatediff_lightning_4step_comfyui.safetensors"
        ],
        "dest": MODELS_DIR / "animatediff_models" / "animatediff_lightning_4step_comfyui.safetensors",
    },
    {
        "name": "animatediff_lightning_workflow.json",
        "category": "reference_workflow",
        "urls": [
            "https://huggingface.co/ByteDance/AnimateDiff-Lightning/resolve/main/comfyui/animatediff_lightning_workflow.json"
        ],
        "dest": DOCS_DIR / "animatediff_lightning_workflow.json",
    },
    {
        "name": "v2_lora_PanLeft.ckpt",
        "category": "motion_lora",
        "urls": [
            "https://huggingface.co/guoyww/animatediff/resolve/main/v2_lora_PanLeft.ckpt"
        ],
        "dest": MODELS_DIR / "animatediff_motion_lora" / "v2_lora_PanLeft.ckpt",
    },
    {
        "name": "v2_lora_PanRight.ckpt",
        "category": "motion_lora",
        "urls": [
            "https://huggingface.co/guoyww/animatediff/resolve/main/v2_lora_PanRight.ckpt"
        ],
        "dest": MODELS_DIR / "animatediff_motion_lora" / "v2_lora_PanRight.ckpt",
    },
    {
        "name": "v2_lora_TiltUp.ckpt",
        "category": "motion_lora",
        "urls": [
            "https://huggingface.co/guoyww/animatediff/resolve/main/v2_lora_TiltUp.ckpt"
        ],
        "dest": MODELS_DIR / "animatediff_motion_lora" / "v2_lora_TiltUp.ckpt",
    },
    {
        "name": "v2_lora_ZoomIn.ckpt",
        "category": "motion_lora",
        "urls": [
            "https://huggingface.co/guoyww/animatediff/resolve/main/v2_lora_ZoomIn.ckpt"
        ],
        "dest": MODELS_DIR / "animatediff_motion_lora" / "v2_lora_ZoomIn.ckpt",
    },
    {
        "name": "v2_lora_ZoomOut.ckpt",
        "category": "motion_lora",
        "urls": [
            "https://huggingface.co/guoyww/animatediff/resolve/main/v2_lora_ZoomOut.ckpt"
        ],
        "dest": MODELS_DIR / "animatediff_motion_lora" / "v2_lora_ZoomOut.ckpt",
    },
    {
        "name": "control_v11p_sd15_openpose.pth",
        "category": "controlnet",
        "urls": [
            "https://huggingface.co/lllyasviel/ControlNet-v1-1/resolve/main/control_v11p_sd15_openpose.pth"
        ],
        "dest": MODELS_DIR / "controlnet" / "control_v11p_sd15_openpose.pth",
    },
    {
        "name": "control_v11f1p_sd15_depth.pth",
        "category": "controlnet",
        "urls": [
            "https://huggingface.co/lllyasviel/ControlNet-v1-1/resolve/main/control_v11f1p_sd15_depth.pth"
        ],
        "dest": MODELS_DIR / "controlnet" / "control_v11f1p_sd15_depth.pth",
    },
    {
        "name": "ip-adapter-plus_sd15.safetensors",
        "category": "ipadapter",
        "urls": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus_sd15.safetensors"
        ],
        "dest": MODELS_DIR / "ipadapter" / "ip-adapter-plus_sd15.safetensors",
    },
    {
        "name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
        "category": "clip_vision",
        "urls": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors"
        ],
        "dest": MODELS_DIR / "clip_vision" / "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
    },
    {
        "name": "rife49.pth",
        "category": "vfi_ckpt",
        "urls": [
            "https://huggingface.co/hfmaster/models-moved/resolve/main/rife/rife49.pth",
            "https://huggingface.co/marduk191/rife/resolve/main/rife49.pth",
            "https://huggingface.co/MachineDelusions/RIFE/resolve/main/rife49.pth",
            "https://huggingface.co/Isi99999/Frame_Interpolation_Models/resolve/main/rife49.pth",
        ],
        "dest": CUSTOM_NODES_DIR / "ComfyUI-Frame-Interpolation" / "ckpts" / "rife" / "rife49.pth",
    },
    {
        "name": "film_net_fp32.pt",
        "category": "vfi_ckpt",
        "urls": [
            "https://github.com/dajes/frame-interpolation-pytorch/releases/download/v1.0.0/film_net_fp32.pt",
            "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/film_net_fp32.pt",
            "https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/film_net_fp32.pt",
        ],
        "dest": CUSTOM_NODES_DIR / "ComfyUI-Frame-Interpolation" / "ckpts" / "film" / "film_net_fp32.pt",
    },
    {
        "name": "face_landmarker.task",
        "category": "aux_ckpt",
        "urls": [
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
        ],
        "dest": CUSTOM_NODES_DIR / "comfyui_controlnet_aux" / "ckpts" / "mediapipe" / "face_landmarker.task",
    },
]


def dir_size_bytes(path: Path, exclude_dirs: set[Path] | None = None) -> int:
    """Recursively measure actual file bytes on disk without following symlinks."""
    if not path.exists():
        return 0
    exclude_resolved = {p.resolve() for p in (exclude_dirs or set())}
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root).resolve()
        if root_path in exclude_resolved:
            dirs[:] = []
            continue
        # Prune excluded subdirectories early
        dirs[:] = [
            d for d in dirs if (root_path / d).resolve() not in exclude_resolved
        ]
        for fname in files:
            fp = Path(root) / fname
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_content_length(session: requests.Session, url: str) -> tuple[str, int | None]:
    """Return (resolved_url, content_length) via HEAD or 1-byte Range GET."""
    try:
        r = session.head(url, allow_redirects=True, timeout=30)
        if r.status_code < 400:
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit():
                return r.url, int(cl)
    except requests.RequestException:
        pass

    r = session.get(
        url,
        headers={"Range": "bytes=0-0"},
        allow_redirects=True,
        stream=True,
        timeout=30,
    )
    r.raise_for_status()
    r.close()
    cr = r.headers.get("Content-Range", "")
    if "/" in cr:
        total_str = cr.rsplit("/", 1)[-1].strip()
        if total_str.isdigit():
            return r.url, int(total_str)
    cl = r.headers.get("Content-Length")
    if cl and cl.isdigit():
        return r.url, int(cl)
    return r.url, None


def current_installed_bytes() -> dict[str, int]:
    """Compute disjoint byte totals for every tracked area."""
    vfi_ckpts = CUSTOM_NODES_DIR / "ComfyUI-Frame-Interpolation" / "ckpts"
    aux_ckpts = CUSTOM_NODES_DIR / "comfyui_controlnet_aux" / "ckpts"

    venv_bytes = dir_size_bytes(VENV_DIR)
    comfy_core_bytes = dir_size_bytes(
        COMFY_DIR, exclude_dirs={MODELS_DIR, CUSTOM_NODES_DIR}
    )
    custom_nodes_bytes = dir_size_bytes(
        CUSTOM_NODES_DIR, exclude_dirs={vfi_ckpts, aux_ckpts}
    )
    models_bytes = dir_size_bytes(MODELS_DIR)
    ckpts_bytes = dir_size_bytes(vfi_ckpts) + dir_size_bytes(aux_ckpts)
    workflow_bytes = (
        (DOCS_DIR / "animatediff_lightning_workflow.json").stat().st_size
        if (DOCS_DIR / "animatediff_lightning_workflow.json").exists()
        else 0
    )

    total = (
        venv_bytes
        + comfy_core_bytes
        + custom_nodes_bytes
        + models_bytes
        + ckpts_bytes
        + workflow_bytes
    )
    return {
        "venv_bytes": venv_bytes,
        "comfyui_core_bytes": comfy_core_bytes,
        "custom_nodes_bytes": custom_nodes_bytes,
        "models_bytes": models_bytes,
        "ckpts_bytes": ckpts_bytes,
        "reference_workflow_bytes": workflow_bytes,
        "total_bytes": total,
    }


def download_with_budget(
    session: requests.Session, asset: dict[str, Any]
) -> dict[str, Any]:
    dest: Path = asset["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded and non-empty
    if dest.exists() and dest.stat().st_size > 0:
        size = dest.stat().st_size
        print(f"[SKIP] {asset['name']} already exists ({size:,} B)")
        return {
            "name": asset["name"],
            "category": asset["category"],
            "url": asset["urls"][0],
            "local_path": str(dest),
            "bytes": size,
            "sha256": sha256_file(dest),
            "status": "present",
        }

    last_err: Exception | None = None
    part_path = dest.with_suffix(dest.suffix + ".part")
    for candidate_url in asset["urls"]:
        for attempt in range(1, 6):
            try:
                resolved_url, content_length = probe_content_length(session, candidate_url)
                snapshot = current_installed_bytes()
                # Subtract existing .part if it lives outside excluded dirs (dest is in models/ or ckpts/ or docs/)
                part_existing = part_path.stat().st_size if part_path.exists() else 0
                used_now = snapshot["total_bytes"] - part_existing
                if content_length is not None:
                    projected = used_now + content_length
                    if attempt == 1:
                        print(
                            f"[CHECK] {asset['name']}: remote={content_length:,} B, "
                            f"current_total={used_now:,} B, projected={projected:,} B / {MAX_TOTAL_BYTES:,} B"
                        )
                    if projected > MAX_TOTAL_BYTES:
                        raise RuntimeError(
                            f"ABORTED: downloading {asset['name']} ({content_length:,} B) "
                            f"would reach {projected:,} B > 20 GB limit ({MAX_TOTAL_BYTES:,} B)."
                        )
                else:
                    print(
                        f"[CHECK] {asset['name']}: Content-Length unknown, current_total={used_now:,} B"
                    )

                existing = part_path.stat().st_size if part_path.exists() else 0
                if content_length is not None and existing > content_length:
                    part_path.unlink(missing_ok=True)
                    existing = 0

                headers: dict[str, str] = {}
                if existing > 0 and content_length is not None and existing < content_length:
                    headers["Range"] = f"bytes={existing}-"
                    print(f"[RESUME] {asset['name']} from byte {existing:,} / {content_length:,} (attempt {attempt}/5)")

                t0 = time.monotonic()
                with session.get(resolved_url, headers=headers, stream=True, timeout=60) as r:
                    if r.status_code == 416:
                        part_path.unlink(missing_ok=True)
                        existing = 0
                        continue
                    r.raise_for_status()
                    if r.status_code == 200 and existing > 0:
                        # Server ignored Range; restart cleanly
                        existing = 0
                    if content_length is None:
                        cl_hdr = r.headers.get("Content-Length")
                        if cl_hdr and cl_hdr.isdigit():
                            content_length = int(cl_hdr) + existing
                            if used_now + content_length > MAX_TOTAL_BYTES:
                                raise RuntimeError(
                                    f"ABORTED mid-header: {asset['name']} ({content_length:,} B) exceeds 20 GB limit."
                                )

                    mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                    downloaded_this_pass = 0
                    with part_path.open(mode) as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            downloaded_this_pass += len(chunk)
                            if used_now + existing + downloaded_this_pass > MAX_TOTAL_BYTES:
                                f.close()
                                part_path.unlink(missing_ok=True)
                                raise RuntimeError(
                                    f"ABORTED during stream: {asset['name']} exceeded 20 GB limit."
                                )
                            f.write(chunk)

                total_got = part_path.stat().st_size
                if content_length is not None and total_got != content_length:
                    raise IOError(
                        f"Incomplete download for {asset['name']}: got {total_got} != {content_length}"
                    )

                os.replace(part_path, dest)
                dt = time.monotonic() - t0
                mb_s = (downloaded_this_pass / 1e6) / max(dt, 0.001)
                digest = sha256_file(dest)
                print(
                    f"[OK] {asset['name']} -> {dest} ({total_got:,} B in {dt:.1f}s, {mb_s:.1f} MB/s)"
                )
                return {
                    "name": asset["name"],
                    "category": asset["category"],
                    "url": candidate_url,
                    "resolved_url": resolved_url,
                    "local_path": str(dest),
                    "bytes": total_got,
                    "sha256": digest,
                    "status": "downloaded",
                }
            except Exception as exc:
                last_err = exc
                if "ABORTED" in str(exc):
                    raise
                print(f"[WARN] Attempt {attempt}/5 failed for {asset['name']} ({candidate_url}): {exc}")
                if attempt < 5:
                    time.sleep(min(2 * attempt, 8))
        # Reset .part before trying a different mirror
        part_path.unlink(missing_ok=True)

    raise RuntimeError(f"All mirrors failed for {asset['name']}: {last_err}")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "WeakestSoldier-Setup/1.0"})

    downloaded_records: list[dict[str, Any]] = []
    for asset in ASSETS:
        rec = download_with_budget(session, asset)
        downloaded_records.append(rec)

    # Per-node-pack sizes (excluding ckpts which are accounted separately)
    custom_node_packs: dict[str, int] = {}
    if CUSTOM_NODES_DIR.exists():
        for entry in sorted(CUSTOM_NODES_DIR.iterdir()):
            if entry.is_dir():
                ckpts_sub = entry / "ckpts"
                custom_node_packs[entry.name] = dir_size_bytes(
                    entry, exclude_dirs={ckpts_sub} if ckpts_sub.exists() else None
                )

    totals = current_installed_bytes()
    if totals["total_bytes"] > MAX_TOTAL_BYTES:
        print(
            f"[ERROR] Final total {totals['total_bytes']:,} B exceeds 20 GB limit!",
            file=sys.stderr,
        )
        return 2

    manifest = {
        "max_budget_bytes": MAX_TOTAL_BYTES,
        "within_budget": totals["total_bytes"] <= MAX_TOTAL_BYTES,
        "summary_bytes": totals,
        "summary_gb": {
            k: round(v / 1_000_000_000, 4) for k, v in totals.items()
        },
        "custom_node_packs_bytes": custom_node_packs,
        "downloaded_assets": downloaded_records,
    }

    tmp_manifest = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, MANIFEST_PATH)

    print("\n=== Download & Disk Budget Summary ===")
    for k, v in totals.items():
        print(f"  {k}: {v:,} B ({v / 1e9:.3f} GB)")
    print(f"Manifest written to: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
