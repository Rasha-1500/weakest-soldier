#!/usr/bin/env python3
"""Phase 3: Build 4x4 labeled contact sheet (output/contact_sheet.png) across all 16 shots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent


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


def _pick_representative_frame(shot_id: str, meta: dict[str, Any]) -> Path:
    frames_dir = PROJECT_DIR / meta.get("frames_dir", f"output/shots/{shot_id}/frames")
    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        raise FileNotFoundError(f"No rendered PNG frames found for shot {shot_id} in {frames_dir}")
    return frames[len(frames) // 2]


def build_contact_sheet(
    scenes_path: Path,
    output_path: Path,
    *,
    cell_width: int = 480,
    cell_height: int = 270,
) -> Path:
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
    shots = scenes["shots"]
    if len(shots) != 16:
        raise ValueError(f"Expected 16 shots in {scenes_path}, found {len(shots)}")

    header_h = 64
    label_h = 54
    pad = 18
    cols = 4
    rows = 4

    total_w = pad * (cols + 1) + cell_width * cols
    total_h = header_h + pad * (rows + 1) + (cell_height + label_h) * rows

    canvas = Image.new("RGB", (total_w, total_h), (24, 27, 34))
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(28)
    label_font = _load_font(17)
    sub_font = _load_font(14)

    draw.rectangle([0, 0, total_w, header_h], fill=(16, 18, 24))
    draw.text(
        (pad, 17),
        "Humanity's Weakest Soldier — Phase 3 Contact Sheet (16 Shots, 8 fps Base Renders)",
        fill=(245, 247, 250),
        font=title_font,
    )

    for idx, shot in enumerate(shots):
        sid = shot["id"]
        meta_path = PROJECT_DIR / "output" / "shots" / sid / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing shot metadata: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        frame_path = _pick_representative_frame(sid, meta)
        with Image.open(frame_path) as im:
            thumb = im.convert("RGB").resize((cell_width, cell_height), Image.Resampling.LANCZOS)

        r, c = divmod(idx, cols)
        x = pad + c * (cell_width + pad)
        y = header_h + pad + r * (cell_height + label_h + pad)

        # Label bar
        draw.rectangle([x, y, x + cell_width, y + label_h], fill=(40, 45, 56))
        line1 = (
            f"#{shot['shot_number']:02d} {sid} | {meta['frames']}f ({shot['target_frames_24fps']}@24) "
            f"| LoRA: {shot['camera_lora']} | Seed: {meta['seed']}"
        )
        res_tag = f"{meta['width']}x{meta['height']}" + (" [OOM-FB]" if meta.get("oom_fallback_used") else "")
        line2 = (
            f"{res_tag} | face: {meta.get('face_fix_mode', 'n/a')} "
            f"| time: {meta.get('total_duration_s', 0)}s"
        )
        draw.text((x + 10, y + 6), line1, fill=(255, 255, 255), font=label_font)
        draw.text((x + 10, y + 30), line2, fill=(190, 200, 215), font=sub_font)

        # Thumbnail image
        canvas.paste(thumb, (x, y + label_h))
        draw.rectangle([x, y, x + cell_width, y + label_h + cell_height], outline=(78, 86, 102), width=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".png.tmp")
    canvas.save(tmp_path, format="PNG")
    tmp_path.replace(output_path)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 4x4 Phase 3 contact sheet PNG")
    parser.add_argument("--scenes", default=str(PROJECT_DIR / "scenes.json"))
    parser.add_argument("--output", default=str(PROJECT_DIR / "output" / "contact_sheet.png"))
    args = parser.parse_args()

    out = build_contact_sheet(Path(args.scenes), Path(args.output))
    with Image.open(out) as im:
        print(f"Built contact sheet: {out} ({im.width}x{im.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
