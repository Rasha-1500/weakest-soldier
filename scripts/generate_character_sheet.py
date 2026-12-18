#!/usr/bin/env python3
"""Phase 2: Generate 4-view character reference sheet for Private Dozer via ComfyUI.

Outputs:
- output/character_sheet/view_1_front.png
- output/character_sheet/view_2_side.png
- output/character_sheet/view_3_three_quarter.png
- output/character_sheet/view_4_face_closeup.png
- output/character_sheet/character_sheet_grid.png
- output/character_sheet/metadata.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from comfy_client import ComfyClient, PeakMemoryTracker, get_memory_snapshot

# Exact immutable character/style/negative constants from R2 / SPEC.md
DOZER = (
    "Private Dozer, thin young soldier, half-closed sleepy eyes, messy black hair, "
    "oversized helmet tilted back, wrinkled olive uniform, cracked phone"
)
STYLE = (
    "2D hand-drawn cartoon, clean bold outlines, flat cel shading, painted background, "
    "warm skin tones, cold steel enemies"
)
NEGATIVE = (
    "text, watermark, logo, extra fingers, extra limbs, deformed face, blurry, gore, "
    "3D render, photorealistic, photograph"
)

CHECKPOINT_NAME = "toonyou_beta6.safetensors"
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 768
DEFAULT_STEPS = 24
DEFAULT_CFG = 7.0
DEFAULT_SAMPLER = "dpmpp_2m"
DEFAULT_SCHEDULER = "karras"

OUT_DIR = PROJECT_DIR / "output" / "character_sheet"

VIEW_SPECS: list[dict[str, Any]] = [
    {
        "key": "view_1_front",
        "filename": "view_1_front.png",
        "label": "View 1: Front",
        "default_seed": 611,
        "prefix": "1boy, army helmet",
        "suffix": "full body front, hands in pockets, gray background",
    },
    {
        "key": "view_2_side",
        "filename": "view_2_side.png",
        "label": "View 2: Side",
        "default_seed": 712,
        "prefix": "1boy, (wearing army helmet:1.2)",
        "suffix": "full body standing boots, side profile facing right",
    },
    {
        "key": "view_3_three_quarter",
        "filename": "view_3_three_quarter.png",
        "label": "View 3: Three-Quarter",
        "default_seed": 603,
        "prefix": "1boy, army helmet",
        "suffix": "three-quarter view, hands in pockets, plain gray background",
    },
    {
        "key": "view_4_face_closeup",
        "filename": "view_4_face_closeup.png",
        "label": "View 4: Face Close-Up",
        "default_seed": 501,
        "prefix": "1boy, army helmet",
        "suffix": "face close-up portrait, plain gray background",
    },
]


def build_prompt_text(suffix: str, prefix: str = "1boy, army helmet") -> str:
    return f"{prefix}, {DOZER}, {suffix}, {STYLE}"


def build_sd15_workflow(
    *,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    filename_prefix: str,
    ckpt_name: str = CHECKPOINT_NAME,
) -> dict[str, Any]:
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt_name},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt_text, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_text, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "denoise": 1.0,
            },
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": filename_prefix},
        },
    }


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        str(PROJECT_DIR / "ComfyUI/custom_nodes/ComfyUI-KJNodes/fonts/TTNorms-Black.otf"),
        str(PROJECT_DIR / "ComfyUI/custom_nodes/ComfyUI-KJNodes/fonts/FreeMono.ttf"),
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_character_grid(
    view_records: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Assemble a clean, labeled 2x2 character sheet grid PNG."""
    images: list[tuple[str, Image.Image]] = []
    for rec in view_records:
        img_path = Path(rec["path"])
        if not img_path.is_absolute():
            img_path = PROJECT_DIR / img_path
        with Image.open(img_path) as im:
            images.append((rec["label"], im.convert("RGB")))

    cell_w = max(im.width for _, im in images)
    cell_h = max(im.height for _, im in images)
    header_h = 56
    label_h = 44
    pad = 24

    grid_w = pad * 3 + cell_w * 2
    grid_h = header_h + pad * 3 + (cell_h + label_h) * 2

    canvas = Image.new("RGB", (grid_w, grid_h), (242, 243, 245))
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(28)
    label_font = _load_font(22)

    title = "Humanity's Weakest Soldier — Private Dozer Character Sheet"
    draw.rectangle([0, 0, grid_w, header_h], fill=(32, 36, 44))
    draw.text((pad, 13), title, fill=(248, 249, 250), font=title_font)

    positions = [
        (pad, header_h + pad),
        (pad * 2 + cell_w, header_h + pad),
        (pad, header_h + pad * 2 + cell_h + label_h),
        (pad * 2 + cell_w, header_h + pad * 2 + cell_h + label_h),
    ]

    for (label, im), (x, y) in zip(images, positions):
        # Label banner above each cell
        draw.rectangle([x, y, x + cell_w, y + label_h], fill=(52, 58, 68))
        draw.text((x + 14, y + 10), label, fill=(255, 255, 255), font=label_font)
        # Paste image centered if dimensions differ
        paste_x = x + (cell_w - im.width) // 2
        paste_y = y + label_h + (cell_h - im.height) // 2
        canvas.paste(im, (paste_x, paste_y))
        draw.rectangle([x, y, x + cell_w, y + label_h + cell_h], outline=(90, 96, 108), width=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".png.tmp")
    canvas.save(tmp_path, format="PNG")
    tmp_path.replace(output_path)
    return output_path


def parse_seed_overrides(items: list[str] | None) -> dict[str, int]:
    overrides: dict[str, int] = {}
    if not items:
        return overrides
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --seed override '{item}', expected key=int")
        k, v = item.split("=", 1)
        overrides[k.strip()] = int(v.strip())
    return overrides


def parse_suffix_overrides(items: list[str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    if not items:
        return overrides
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --suffix override '{item}', expected key=text")
        k, v = item.split("=", 1)
        overrides[k.strip()] = v.strip()
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Dozer 4-view character sheet via ComfyUI")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--cfg", type=float, default=DEFAULT_CFG)
    parser.add_argument("--sampler", default=DEFAULT_SAMPLER)
    parser.add_argument("--scheduler", default=DEFAULT_SCHEDULER)
    parser.add_argument(
        "--views",
        nargs="*",
        help="Optional subset of view keys to regenerate (e.g., view_2_side view_4_face_closeup)",
    )
    parser.add_argument(
        "--seed",
        action="append",
        help="Override seed for a view: e.g. --seed view_2_side=2022",
    )
    parser.add_argument(
        "--suffix",
        action="append",
        help="Override prompt suffix for a view: e.g. --suffix view_2_side='...'",
    )
    parser.add_argument("--grid-only", action="store_true", help="Only rebuild 2x2 grid from existing views")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "metadata.json"
    existing_meta: dict[str, Any] = {}
    if meta_path.exists():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    existing_views = {v["key"]: v for v in existing_meta.get("views", []) if "key" in v}

    seed_overrides = parse_seed_overrides(args.seed)
    suffix_overrides = parse_suffix_overrides(args.suffix)
    selected_views = set(args.views) if args.views else {v["key"] for v in VIEW_SPECS}

    client = ComfyClient()
    stats = client.wait_for_ready(timeout_s=20.0)
    print(
        f"ComfyUI ready: version={stats['system'].get('comfyui_version')} "
        f"device={stats['devices'][0].get('name')}"
    )

    view_records: list[dict[str, Any]] = []

    if not args.grid_only:
        with PeakMemoryTracker(client, interval_s=0.5) as mem_tracker:
            for spec in VIEW_SPECS:
                key = spec["key"]
                out_file = OUT_DIR / spec["filename"]

                if key not in selected_views and key in existing_views and out_file.exists():
                    rec = existing_views[key]
                    if key in seed_overrides:
                        rec["seed"] = seed_overrides[key]
                    view_records.append(rec)
                    continue

                seed = seed_overrides.get(key, spec["default_seed"])
                suffix = suffix_overrides.get(key, spec["suffix"])
                prompt_text = build_prompt_text(suffix, spec.get("prefix", "1boy, army helmet"))

                workflow = build_sd15_workflow(
                    prompt_text=prompt_text,
                    negative_text=NEGATIVE,
                    seed=seed,
                    width=args.width,
                    height=args.height,
                    steps=args.steps,
                    cfg=args.cfg,
                    sampler_name=args.sampler,
                    scheduler=args.scheduler,
                    filename_prefix=f"character_sheet/{key}",
                )

                t0 = time.monotonic()
                prompt_id, history = client.run_workflow(
                    workflow,
                    step_key=f"character_sheet:{key}",
                    timeout_s=300.0,
                )
                elapsed = round(time.monotonic() - t0, 2)

                files = client.extract_output_files(history)
                image_files = [f for f in files if f["filename"].lower().endswith((".png", ".jpg", ".webp"))]
                if not image_files:
                    raise RuntimeError(f"No image output returned for {key} (prompt_id={prompt_id})")

                client.save_output_file(image_files[0], out_file)
                with Image.open(out_file) as im:
                    actual_w, actual_h = im.size

                rec = {
                    "key": key,
                    "label": spec["label"],
                    "path": str(out_file.relative_to(PROJECT_DIR)),
                    "seed": seed,
                    "width": actual_w,
                    "height": actual_h,
                    "steps": args.steps,
                    "cfg": args.cfg,
                    "sampler_name": args.sampler,
                    "scheduler": args.scheduler,
                    "checkpoint": CHECKPOINT_NAME,
                    "prompt": prompt_text,
                    "suffix": suffix,
                    "negative_prompt": NEGATIVE,
                    "prompt_id": prompt_id,
                    "duration_s": elapsed,
                }
                view_records.append(rec)
                print(f"Generated {rec['path']} ({actual_w}x{actual_h}, seed={seed}, {elapsed}s)")

        mem_summary = mem_tracker.summary()
        client.free_memory(unload_models=True, free_memory=True)
        post_free_mem = get_memory_snapshot(client)
    else:
        for spec in VIEW_SPECS:
            key = spec["key"]
            if key in existing_views:
                view_records.append(existing_views[key])
            else:
                out_file = OUT_DIR / spec["filename"]
                with Image.open(out_file) as im:
                    w, h = im.size
                view_records.append(
                    {
                        "key": key,
                        "label": spec["label"],
                        "path": str(out_file.relative_to(PROJECT_DIR)),
                        "seed": spec["default_seed"],
                        "width": w,
                        "height": h,
                        "steps": args.steps,
                        "cfg": args.cfg,
                        "sampler_name": args.sampler,
                        "scheduler": args.scheduler,
                        "checkpoint": CHECKPOINT_NAME,
                        "prompt": build_prompt_text(spec["suffix"], spec.get("prefix", "1boy, army helmet")),
                        "suffix": spec["suffix"],
                        "negative_prompt": NEGATIVE,
                    }
                )
        mem_summary = existing_meta.get("memory_summary", {})
        post_free_mem = get_memory_snapshot(client)

    grid_path = build_character_grid(view_records, OUT_DIR / "character_sheet_grid.png")
    with Image.open(grid_path) as gim:
        grid_w, grid_h = gim.size

    metadata = {
        "checkpoint": CHECKPOINT_NAME,
        "constants": {
            "DOZER": DOZER,
            "STYLE": STYLE,
            "NEGATIVE": NEGATIVE,
        },
        "sampling": {
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "cfg": args.cfg,
            "sampler_name": args.sampler,
            "scheduler": args.scheduler,
        },
        "views": view_records,
        "grid_path": str(grid_path.relative_to(PROJECT_DIR)),
        "grid_dimensions": {"width": grid_w, "height": grid_h},
        "memory_summary": mem_summary,
        "post_free_memory": post_free_mem,
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Built grid: {grid_path} ({grid_w}x{grid_h})")
    print(f"Saved metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
