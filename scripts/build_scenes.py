#!/usr/bin/env python3
"""Phase 3: Generate and validate canonical scenes.json for Humanity's Weakest Soldier."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from comfy_client import ComfyClient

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
COMPOSITION_RULE = (
    "The army faces screen right; Dozer is at far left and lower than everyone else."
)

MOTION_LORA_MAP: dict[str, str | None] = {
    "none": None,
    "PanLeft": "v2_lora_PanLeft.ckpt",
    "PanRight": "v2_lora_PanRight.ckpt",
    "TiltUp": "v2_lora_TiltUp.ckpt",
    "ZoomIn": "v2_lora_ZoomIn.ckpt",
    "ZoomOut": "v2_lora_ZoomOut.ckpt",
}

COMPOSITION_CUE_ARMY_ONLY = "army facing screen right"
COMPOSITION_CUE_ARMY_AND_DOZER = (
    "army facing screen right, Private Dozer at far left and lower"
)
COMPOSITION_CUE_SOLO_DOZER = "Private Dozer at far left and lower frame"

RAW_SHOTS: list[dict[str, Any]] = [
    {
        "shot_number": 1,
        "id": "1A",
        "frames": 28,
        "camera_lora": "PanLeft",
        "has_dozer": False,
        "allow_depth_controlnet": True,
        "face_fix": False,
        "seed": 1001,
        "shot_text": (
            "desert plain at dawn, thousands of soldiers in perfect rows, gold dust, "
            "long shadows, wide shot"
        ),
        "camera": "extreme wide, high",
        "composition_cue": COMPOSITION_CUE_ARMY_ONLY,
        "overlay_text": None,
    },
    {
        "shot_number": 2,
        "id": "1B",
        "frames": 28,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1002,
        "shot_text": (
            "DOZER asleep on his backpack behind the last row, rolls over lazily, "
            "medium shot"
        ),
        "camera": "medium, eye level",
        "composition_cue": COMPOSITION_CUE_ARMY_AND_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 3,
        "id": "2A",
        "frames": 28,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1003,
        "shot_text": (
            "muddy trench in heavy rain, soldiers digging, a sergeant throws a shovel to DOZER"
        ),
        "camera": "wide, eye level",
        "composition_cue": COMPOSITION_CUE_ARMY_AND_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 4,
        "id": "2B",
        "frames": 28,
        "camera_lora": "ZoomIn",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1004,
        "shot_text": (
            "DOZER lying under an umbrella, feet resting on the shovel, warm lantern, "
            "high angle"
        ),
        "camera": "medium, high",
        "composition_cue": COMPOSITION_CUE_SOLO_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 5,
        "id": "3A",
        "frames": 32,
        "camera_lora": "PanRight",
        "has_dozer": False,
        "allow_depth_controlnet": True,
        "face_fix": False,
        "seed": 1005,
        "shot_text": (
            "soldiers hacking through dense jungle, sweating, green light shafts, side view"
        ),
        "camera": "wide side view",
        "composition_cue": COMPOSITION_CUE_ARMY_ONLY,
        "overlay_text": None,
    },
    {
        "shot_number": 6,
        "id": "3B",
        "frames": 32,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1006,
        "shot_text": (
            "DOZER riding a supply cart, eating a banana, fanning himself with a leaf"
        ),
        "camera": "medium side view, slightly low",
        "composition_cue": COMPOSITION_CUE_SOLO_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 7,
        "id": "4A",
        "frames": 32,
        "camera_lora": "ZoomIn",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1007,
        "shot_text": (
            "snowy camp at night, soldiers sharpening blades by a fire, DOZER far behind "
            "in a sleeping bag using his phone"
        ),
        "camera": "wide, eye level",
        "composition_cue": COMPOSITION_CUE_ARMY_AND_DOZER,
        "overlay_text": "SEARCH: how to look busy in a war",
    },
    {
        "shot_number": 8,
        "id": "4B",
        "frames": 32,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1008,
        "shot_text": (
            "close-up of DOZER holding a map upside down, nodding seriously, "
            "an officer walks past, blue screen glow"
        ),
        "camera": "close-up, eye level",
        "composition_cue": None,
        "overlay_text": None,
    },
    {
        "shot_number": 9,
        "id": "5A",
        "frames": 28,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1009,
        "shot_text": (
            "close-up of DOZER horrified, staring at his phone, orange firelight"
        ),
        "camera": "extreme close-up",
        "composition_cue": None,
        "overlay_text": "BATTERY 2%",
    },
    {
        "shot_number": 10,
        "id": "5B",
        "frames": 28,
        "camera_lora": "ZoomOut",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1010,
        "shot_text": (
            "ruined city, giant war machines, soldiers charging, DOZER turning his back "
            "and walking away"
        ),
        "camera": "wide, low",
        "composition_cue": COMPOSITION_CUE_ARMY_AND_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 11,
        "id": "6A",
        "frames": 28,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1011,
        "shot_text": (
            "DOZER shuffling through a scrapyard in slippers, testing broken sockets, "
            "purple night"
        ),
        "camera": "full body, eye level",
        "composition_cue": COMPOSITION_CUE_SOLO_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 12,
        "id": "6B",
        "frames": 28,
        "camera_lora": "TiltUp",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1012,
        "shot_text": (
            "low angle, DOZER beside a thick cable looking up at a huge glowing generator, "
            "red warning lights"
        ),
        "camera": "wide, very low",
        "composition_cue": COMPOSITION_CUE_SOLO_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 13,
        "id": "7A",
        "frames": 32,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": False,
        "seed": 1013,
        "shot_text": (
            "DOZER straining to pull an enormous electric plug, close-up of hands"
        ),
        "camera": "close-up of hands",
        "composition_cue": None,
        "overlay_text": None,
    },
    {
        "shot_number": 14,
        "id": "7B",
        "frames": 32,
        "camera_lora": "ZoomIn",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1014,
        "shot_text": (
            "DOZER smiling as his phone charges, war machines behind him powering down "
            "into darkness"
        ),
        "camera": "medium, eye level",
        "composition_cue": COMPOSITION_CUE_SOLO_DOZER,
        "overlay_text": None,
    },
    {
        "shot_number": 15,
        "id": "8A",
        "frames": 32,
        "camera_lora": "none",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1015,
        "shot_text": (
            "cliff at sunset, army cheering, a general pinning a medal on DOZER at the front"
        ),
        "camera": "medium close-up, low",
        "composition_cue": None,
        "overlay_text": None,
    },
    {
        "shot_number": 16,
        "id": "8B",
        "frames": 32,
        "camera_lora": "ZoomOut",
        "has_dozer": True,
        "allow_depth_controlnet": False,
        "face_fix": True,
        "seed": 1016,
        "shot_text": (
            "DOZER lying down while the whole army turns around, leaving him at the back, "
            "wide shot"
        ),
        "camera": "extreme wide, high",
        "composition_cue": COMPOSITION_CUE_ARMY_AND_DOZER,
        "overlay_text": None,
    },
]


def load_beta_schedule_from_workflow(workflow_path: Path) -> str:
    if not workflow_path.exists():
        raise FileNotFoundError(
            f"Official AnimateDiff-Lightning workflow not found at {workflow_path}"
        )
    wf = json.loads(workflow_path.read_text(encoding="utf-8"))
    for node in wf.get("nodes", []):
        if node.get("type") == "ADE_AnimateDiffLoaderGen1":
            values = node.get("widgets_values") or []
            if len(values) >= 2 and isinstance(values[1], str):
                return values[1]
    raise RuntimeError(
        f"ADE_AnimateDiffLoaderGen1 beta_schedule not found in {workflow_path}"
    )


def verify_beta_schedule_live(beta_schedule: str) -> bool:
    """Verify beta_schedule against live ComfyUI /object_info if reachable."""
    try:
        client = ComfyClient()
        info = client.get_object_info("ADE_AnimateDiffLoaderGen1")
        node_info = info.get("ADE_AnimateDiffLoaderGen1", {})
        options = (
            node_info.get("input", {})
            .get("required", {})
            .get("beta_schedule", [None, {}])[1]
            .get("options", [])
        )
        if options and beta_schedule not in options:
            raise ValueError(
                f"beta_schedule {beta_schedule!r} not in live ComfyUI options: {options}"
            )
        return bool(options)
    except Exception as exc:
        print(f"Warning: could not verify beta_schedule against live ComfyUI: {exc}")
        return False


def build_prompt(shot_text: str, camera: str, composition_cue: str | None) -> str:
    expanded = shot_text.replace("DOZER", DOZER)
    parts = [STYLE, expanded, camera]
    if composition_cue:
        parts.append(composition_cue)
    return ", ".join(parts)


def build_scenes_data(workflow_path: Path) -> dict[str, Any]:
    beta_schedule = load_beta_schedule_from_workflow(workflow_path)
    verify_beta_schedule_live(beta_schedule)

    fps = 8
    target_fps = 24
    interp_factor = 3

    shots: list[dict[str, Any]] = []
    current_frame_24 = 0
    for raw in RAW_SHOTS:
        frames_8 = int(raw["frames"])
        frames_24 = frames_8 * interp_factor
        start_s = round(current_frame_24 / target_fps, 3)
        end_s = round((current_frame_24 + frames_24) / target_fps, 3)
        current_frame_24 += frames_24

        camera_lora = raw["camera_lora"]
        if camera_lora not in MOTION_LORA_MAP:
            raise ValueError(f"Unknown camera_lora: {camera_lora}")

        prompt = build_prompt(
            raw["shot_text"], raw["camera"], raw["composition_cue"]
        )
        shots.append(
            {
                "shot_number": raw["shot_number"],
                "id": raw["id"],
                "frames": frames_8,
                "target_frames_24fps": frames_24,
                "start_s": start_s,
                "end_s": end_s,
                "camera_lora": camera_lora,
                "motion_lora_file": MOTION_LORA_MAP[camera_lora],
                "shot_text": raw["shot_text"],
                "camera": raw["camera"],
                "composition_cue": raw["composition_cue"],
                "has_dozer": raw["has_dozer"],
                "allow_depth_controlnet": raw["allow_depth_controlnet"],
                "face_fix": raw["face_fix"],
                "seed": raw["seed"],
                "prompt": prompt,
                "negative_prompt": NEGATIVE,
                "overlay_text": raw["overlay_text"],
            }
        )

    total_frames_final = sum(s["target_frames_24fps"] for s in shots)
    total_duration_seconds = round(total_frames_final / target_fps, 3)

    data: dict[str, Any] = {
        "title": "Humanity's Weakest Soldier",
        "constants": {
            "DOZER": DOZER,
            "STYLE": STYLE,
            "NEGATIVE": NEGATIVE,
            "COMPOSITION_RULE": COMPOSITION_RULE,
        },
        "render_settings": {
            "checkpoint": "toonyou_beta6.safetensors",
            "motion_model": "animatediff_lightning_4step_comfyui.safetensors",
            "ipadapter_model": "ip-adapter-plus_sd15.safetensors",
            "clip_vision_model": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
            "openpose_controlnet": "control_v11p_sd15_openpose.pth",
            "depth_controlnet": "control_v11f1p_sd15_depth.pth",
            "width": 768,
            "height": 432,
            "oom_fallback_width": 640,
            "oom_fallback_height": 360,
            "fps": fps,
            "context_length": 16,
            "context_overlap": 4,
            "steps": 4,
            "sampler_name": "euler",
            "scheduler": "sgm_uniform",
            "cfg": 1.5,
            "beta_schedule": beta_schedule,
            "motion_lora_strength": 0.7,
            "ipadapter_weight": 0.7,
            "openpose_strength": 0.8,
            "openpose_end_percent": 0.7,
            "face_detailer": {
                "steps": 16,
                "sampler_name": "euler",
                "scheduler": "karras",
                "cfg": 5.5,
                "denoise": 0.25,
                "guide_size": 384,
                "max_size": 512,
                "bbox_dilation": 10,
                "feather": 16,
                "cycle": 1,
            },
            "target_fps": target_fps,
            "interpolation_factor": interp_factor,
            "target_width": 1920,
            "target_height": 1080,
            "resize_method": "lanczos",
            "total_frames_final": total_frames_final,
            "total_duration_seconds": total_duration_seconds,
        },
        "shots": shots,
    }
    validate_scenes_data(data)
    return data


def validate_scenes_data(data: dict[str, Any]) -> None:
    expected_ids = [
        "1A", "1B", "2A", "2B", "3A", "3B", "4A", "4B",
        "5A", "5B", "6A", "6B", "7A", "7B", "8A", "8B",
    ]
    shots = data.get("shots", [])
    assert len(shots) == 16, f"Expected 16 shots, got {len(shots)}"
    assert [s["id"] for s in shots] == expected_ids, "Shot IDs or order mismatch"
    assert [s["seed"] for s in shots] == list(range(1001, 1017)), "Seed mismatch"
    for s in shots:
        assert s["frames"] in (28, 32), f"Invalid frame count on {s['id']}"
        assert s["target_frames_24fps"] == s["frames"] * 3
        expected_dozer = s["id"] not in ("1A", "3A")
        assert s["has_dozer"] == expected_dozer, f"has_dozer mismatch on {s['id']}"
        if expected_dozer:
            assert DOZER in s["prompt"], f"DOZER missing in prompt for {s['id']}"
        assert STYLE in s["prompt"], f"STYLE missing in prompt for {s['id']}"
        assert s["negative_prompt"] == NEGATIVE
    rs = data["render_settings"]
    assert rs["total_frames_final"] == 1440
    assert rs["total_duration_seconds"] == 60.0
    assert rs["beta_schedule"] == "sqrt_linear (AnimateDiff)"


def main() -> int:
    workflow_path = PROJECT_DIR / "docs" / "animatediff_lightning_workflow.json"
    out_path = PROJECT_DIR / "scenes.json"
    data = build_scenes_data(workflow_path)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path} ({len(data['shots'])} shots, "
        f"8fps_total={sum(s['frames'] for s in data['shots'])}, "
        f"24fps_total={data['render_settings']['total_frames_final']}, "
        f"duration={data['render_settings']['total_duration_seconds']}s, "
        f"beta_schedule={data['render_settings']['beta_schedule']!r})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
