#!/usr/bin/env python3
"""Phase 3: Render individual shots (1B 16-frame pilot or all 16 shots) via ComfyUI.

Supports:
- Checkpoint 3 pilot: --shot 1B --frames 16 --pilot
- Sequential full/subset render: --all or --shots 1A 1B ...
- Resume mode (default): skips shots with valid metadata.json and exact frame count unless --force
- Clean ComfyUI restart between shots (--cache-none + --lowvram) to prevent Metal/MPS heap accumulation
- Stage-1 wall-clock & KSampler stall watchdog treating MPS swap thrashing as OOM -> 640x360 fallback
- Conditional OpenPose (input/<id>.mp4) / Depth (input/<id>_depth.png) ControlNet
- IPAdapterPlus multi-ref conditioning for Dozer shots
- AnimateDiff-Lightning 4-step + Motion LoRA (PanLeft/PanRight/TiltUp/ZoomIn/ZoomOut)
- Face Fix via MediaPipe-FaceMeshPreprocessor -> MediaPipeFaceMeshToSEGS -> DetailerForEach
  with automatic KJNodes CreateShapeMask -> MaskToSEGS -> DetailerForEach fallback when
  0 SEGS are detected across the shot.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import av
import imageio_ffmpeg
import numpy as np
import requests
from PIL import Image, ImageDraw

try:
    import websocket  # type: ignore
except ImportError:  # pragma: no cover
    websocket = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from comfy_client import (
    ComfyClient,
    ComfyNodeExecutionError,
    ComfyOOMError,
    NodeExecutionFailure,
    PeakMemoryTracker,
    get_memory_snapshot,
    is_oom_error,
)

REQUIRED_NODES = [
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "LoadImage",
    "SaveImage",
    "ImageBatch",
    "ADE_AnimateDiffLoaderGen1",
    "ADE_AnimateDiffUniformContextOptions",
    "ADE_AnimateDiffLoRALoader",
    "ADE_MultivalDynamic",
    "IPAdapterModelLoader",
    "CLIPVisionLoader",
    "IPAdapterAdvanced",
    "ACN_ControlNetLoaderAdvanced",
    "ACN_AdvancedControlNetApply",
    "DWPreprocessor",
    "DepthAnythingV2Preprocessor",
    "MediaPipe-FaceMeshPreprocessor",
    "MediaPipeFaceMeshToSEGS",
    "DetailerForEach",
    "ImpactImageBatchToImageList",
    "ImageListToImageBatch",
    "CreateShapeMask",
    "MaskToSEGS",
    "VHS_LoadVideo",
    "VHS_LoadImagesPath",
    "VHS_VideoCombine",
]


def _find_comfyui_pids() -> list[int]:
    pids: list[int] = []
    try:
        out = subprocess.check_output(["/usr/bin/ps", "-ax", "-o", "pid=,command="], text=True)
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                pid_s, cmd = parts
                if "ComfyUI/main.py" in cmd or ("main.py" in cmd and "--port 8188" in cmd):
                    pids.append(int(pid_s))
    except Exception:
        pass
    return pids


def stop_comfyui_server(timeout_s: float = 10.0) -> None:
    pids = _find_comfyui_pids()
    if not pids:
        return
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _find_comfyui_pids():
            return
        time.sleep(0.3)
    for pid in _find_comfyui_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(0.5)


def start_comfyui_server(client: ComfyClient, *, cache_none: bool = True) -> dict[str, Any]:
    log_dir = PROJECT_DIR / "output"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "comfyui_server.log"
    comfy_raw = log_dir / "comfy_raw"
    comfy_raw.mkdir(parents=True, exist_ok=True)

    venv_python = PROJECT_DIR / "venv" / "bin" / "python"
    main_py = PROJECT_DIR / "ComfyUI" / "main.py"

    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env["VHS_FORCE_FFMPEG_PATH"] = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        str(venv_python),
        str(main_py),
        "--enable-manager",
        "--lowvram",
        "--listen",
        "127.0.0.1",
        "--port",
        "8188",
        "--output-directory",
        str(comfy_raw),
    ]
    if cache_none:
        cmd.append("--cache-none")

    with log_path.open("ab") as log_fh:
        log_fh.write(f"\n=== Launching ComfyUI ({' '.join(cmd)}) ===\n".encode("utf-8"))
        subprocess.Popen(
            cmd,
            cwd=str(PROJECT_DIR),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return client.wait_for_ready(timeout_s=90.0, poll_interval_s=1.0)


def restart_comfyui_server(client: ComfyClient, *, cache_none: bool = True) -> dict[str, Any]:
    print("Restarting ComfyUI cleanly to reset Metal/MPS memory...", flush=True)
    stop_comfyui_server()
    return start_comfyui_server(client, cache_none=cache_none)


def ensure_comfyui_running(client: ComfyClient, *, cache_none: bool = True) -> dict[str, Any]:
    """Check /system_stats; if unreachable, start ComfyUI cleanly and wait."""
    if client.is_healthy():
        return client.get_system_stats()
    return start_comfyui_server(client, cache_none=cache_none)


def verify_required_nodes(client: ComfyClient) -> dict[str, Any]:
    info = client.get_object_info()
    missing = [n for n in REQUIRED_NODES if n not in info]
    if missing:
        raise RuntimeError(f"ComfyUI /object_info is missing required nodes: {missing}")
    return info


def stage_dozer_refs(client: ComfyClient) -> list[str]:
    """Ensure input/dozer_ref_{1,2,3}.png exist and are staged in ComfyUI/input/."""
    names: list[str] = []
    comfy_input_dir = PROJECT_DIR / "ComfyUI" / "input"
    comfy_input_dir.mkdir(parents=True, exist_ok=True)
    for idx in (1, 2, 3):
        src = PROJECT_DIR / "input" / f"dozer_ref_{idx}.png"
        if not src.exists():
            raise FileNotFoundError(f"Missing Checkpoint 2 Dozer ref: {src}")
        upload_res = client.upload_image(src, overwrite=True)
        names.append(upload_res["name"])
    return names


def is_shot_complete(
    shot: dict[str, Any],
    *,
    pilot: bool = False,
    frames_override: int | None = None,
    output_key_override: str | None = None,
) -> tuple[bool, str]:
    shot_id = shot["id"]
    frames = int(frames_override or shot["frames"])
    if output_key_override:
        out_key = output_key_override
    else:
        out_key = f"{shot_id}_pilot{frames}" if pilot else shot_id
    shot_dir = PROJECT_DIR / "output" / "shots" / out_key
    meta_path = shot_dir / "metadata.json"
    if not meta_path.exists():
        return False, "missing metadata.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"corrupt metadata.json ({exc})"

    if int(meta.get("frames", -1)) != frames:
        return False, f"frame count mismatch ({meta.get('frames')} != {frames})"

    frames_dir = PROJECT_DIR / meta.get("frames_dir", f"output/shots/{out_key}/frames")
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if len(pngs) != frames:
        return False, f"PNG count mismatch ({len(pngs)} != {frames})"
    if any(p.stat().st_size == 0 for p in pngs):
        return False, "empty PNG frame detected"

    return True, (
        f"{meta.get('width')}x{meta.get('height')}, {frames}f, "
        f"face={meta.get('face_fix_mode')}, dur={meta.get('total_duration_s')}s"
    )


def prepare_openpose_video(
    shot_id: str,
    target_frames: int,
    width: int,
    height: int,
) -> str | None:
    """If input/<id>.mp4 exists, normalize/pad to >= target_frames in ComfyUI/input/."""
    src_mp4 = PROJECT_DIR / "input" / f"{shot_id}.mp4"
    if not src_mp4.exists():
        return None

    comfy_input = PROJECT_DIR / "ComfyUI" / "input"
    comfy_input.mkdir(parents=True, exist_ok=True)
    staged_name = f"{shot_id}_pose_{width}x{height}_{target_frames}f.mp4"
    dst_mp4 = comfy_input / staged_name

    frames_pil: list[Image.Image] = []
    with av.open(str(src_mp4)) as container:
        stream = container.streams.video[0]
        src_fps = float(stream.average_rate or 8.0)
        raw_frames = [
            frame.to_image().convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            for frame in container.decode(video=0)
        ]

    if not raw_frames:
        raise RuntimeError(f"ControlNet pose video {src_mp4} contains 0 video frames")

    if abs(src_fps - 8.0) > 0.5 and len(raw_frames) > 1:
        duration_s = len(raw_frames) / src_fps
        sampled_count = max(1, int(round(duration_s * 8.0)))
        for i in range(sampled_count):
            src_idx = min(len(raw_frames) - 1, int(round((i / 8.0) * src_fps)))
            frames_pil.append(raw_frames[src_idx])
    else:
        frames_pil = list(raw_frames)

    while len(frames_pil) < target_frames:
        frames_pil.append(frames_pil[-1])
    frames_pil = frames_pil[:target_frames]

    tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")
    with av.open(str(tmp_mp4), mode="w") as out_container:
        out_stream = out_container.add_stream("h264", rate=8)
        out_stream.width = width
        out_stream.height = height
        out_stream.pix_fmt = "yuv420p"
        for im in frames_pil:
            vf = av.VideoFrame.from_image(im)
            for pkt in out_stream.encode(vf):
                out_container.mux(pkt)
        for pkt in out_stream.encode():
            out_container.mux(pkt)
    tmp_mp4.replace(dst_mp4)
    return staged_name


def prepare_depth_image(client: ComfyClient, shot: dict[str, Any]) -> str | None:
    if not shot.get("allow_depth_controlnet"):
        return None
    src = PROJECT_DIR / "input" / f"{shot['id']}_depth.png"
    if not src.exists():
        return None
    res = client.upload_image(src, overwrite=True)
    return res["name"]


def build_stage1_workflow(
    *,
    shot: dict[str, Any],
    render_settings: dict[str, Any],
    width: int,
    height: int,
    frames: int,
    out_prefix: str,
    dozer_ref_names: list[str],
    pose_video_name: str | None,
    depth_image_name: str | None,
    ipadapter_start_at: float = 0.0,
    ipadapter_end_at: float = 1.0,
    ipadapter_weight_type: str = "linear",
    ipadapter_embeds_scaling: str = "V only",
    fuse_method: str = "flat",
    motion_scale: float = 1.0,
    drop_size: int = 24,
) -> dict[str, Any]:
    wf: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": render_settings["checkpoint"]},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": shot["prompt"], "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": shot["negative_prompt"], "clip": ["1", 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": frames},
        },
    }

    model_ref: list[Any] = ["1", 0]

    if shot.get("has_dozer"):
        wf["10"] = {"class_type": "LoadImage", "inputs": {"image": dozer_ref_names[0]}}
        wf["11"] = {"class_type": "LoadImage", "inputs": {"image": dozer_ref_names[1]}}
        wf["12"] = {"class_type": "LoadImage", "inputs": {"image": dozer_ref_names[2]}}
        wf["13"] = {
            "class_type": "ImageBatch",
            "inputs": {"image1": ["10", 0], "image2": ["11", 0]},
        }
        wf["14"] = {
            "class_type": "ImageBatch",
            "inputs": {"image1": ["13", 0], "image2": ["12", 0]},
        }
        wf["15"] = {
            "class_type": "IPAdapterModelLoader",
            "inputs": {"ipadapter_file": render_settings["ipadapter_model"]},
        }
        wf["16"] = {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": render_settings["clip_vision_model"]},
        }
        wf["17"] = {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": model_ref,
                "ipadapter": ["15", 0],
                "image": ["14", 0],
                "weight": float(render_settings["ipadapter_weight"]),
                "weight_type": ipadapter_weight_type,
                "combine_embeds": "average",
                "start_at": float(ipadapter_start_at),
                "end_at": float(ipadapter_end_at),
                "embeds_scaling": ipadapter_embeds_scaling,
                "clip_vision": ["16", 0],
            },
        }
        model_ref = ["17", 0]

    wf["20"] = {
        "class_type": "ADE_AnimateDiffUniformContextOptions",
        "inputs": {
            "context_length": int(render_settings["context_length"]),
            "context_stride": 1,
            "context_overlap": int(render_settings["context_overlap"]),
            "context_schedule": "uniform",
            "closed_loop": False,
            "fuse_method": fuse_method,
        },
    }

    ad_inputs: dict[str, Any] = {
        "model": model_ref,
        "model_name": render_settings["motion_model"],
        "beta_schedule": render_settings["beta_schedule"],
        "context_options": ["20", 0],
    }

    if abs(float(motion_scale) - 1.0) > 1e-6:
        wf["23"] = {
            "class_type": "ADE_MultivalDynamic",
            "inputs": {"float_val": float(motion_scale)},
        }
        ad_inputs["scale_multival"] = ["23", 0]

    motion_lora_file = shot.get("motion_lora_file")
    if shot.get("camera_lora") != "none" and motion_lora_file:
        wf["21"] = {
            "class_type": "ADE_AnimateDiffLoRALoader",
            "inputs": {
                "name": motion_lora_file,
                "strength": float(render_settings["motion_lora_strength"]),
            },
        }
        ad_inputs["motion_lora"] = ["21", 0]

    wf["22"] = {
        "class_type": "ADE_AnimateDiffLoaderGen1",
        "inputs": ad_inputs,
    }
    model_ref = ["22", 0]

    pos_ref: list[Any] = ["2", 0]
    neg_ref: list[Any] = ["3", 0]

    if pose_video_name is not None:
        wf["30"] = {
            "class_type": "VHS_LoadVideo",
            "inputs": {
                "video": pose_video_name,
                "force_rate": float(render_settings["fps"]),
                "custom_width": width,
                "custom_height": height,
                "frame_load_cap": frames,
                "skip_first_frames": 0,
                "select_every_nth": 1,
                "format": "None",
                "force_size": "Custom",
            },
        }
        wf["31"] = {
            "class_type": "DWPreprocessor",
            "inputs": {
                "image": ["30", 0],
                "detect_hand": "enable",
                "detect_body": "enable",
                "detect_face": "enable",
                "resolution": width,
                "bbox_detector": "yolox_l.onnx",
                "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
                "scale_stick_for_xinsr_cn": "disable",
            },
        }
        wf["32"] = {
            "class_type": "ACN_ControlNetLoaderAdvanced",
            "inputs": {"cnet": render_settings["openpose_controlnet"]},
        }
        wf["33"] = {
            "class_type": "ACN_AdvancedControlNetApply",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["32", 0],
                "image": ["31", 0],
                "strength": float(render_settings["openpose_strength"]),
                "start_percent": 0.0,
                "end_percent": float(render_settings["openpose_end_percent"]),
            },
        }
        pos_ref = ["33", 0]
        neg_ref = ["33", 1]
    elif depth_image_name is not None:
        wf["34"] = {
            "class_type": "LoadImage",
            "inputs": {"image": depth_image_name},
        }
        wf["35"] = {
            "class_type": "DepthAnythingV2Preprocessor",
            "inputs": {
                "image": ["34", 0],
                "ckpt_name": "depth_anything_v2_vitl.pth",
                "resolution": width,
            },
        }
        wf["36"] = {
            "class_type": "ACN_ControlNetLoaderAdvanced",
            "inputs": {"cnet": render_settings["depth_controlnet"]},
        }
        wf["37"] = {
            "class_type": "ACN_AdvancedControlNetApply",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["36", 0],
                "image": ["35", 0],
                "strength": 0.5,
                "start_percent": 0.0,
                "end_percent": 0.7,
            },
        }
        pos_ref = ["37", 0]
        neg_ref = ["37", 1]

    wf["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": int(shot["seed"]),
            "steps": int(render_settings["steps"]),
            "cfg": float(render_settings["cfg"]),
            "sampler_name": render_settings["sampler_name"],
            "scheduler": render_settings["scheduler"],
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["4", 0],
            "denoise": 1.0,
        },
    }
    wf["41"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["40", 0], "vae": ["1", 2]},
    }
    wf["42"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["41", 0], "filename_prefix": f"{out_prefix}/frame"},
    }
    wf["43"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["41", 0],
            "frame_rate": float(render_settings["fps"]),
            "loop_count": 0,
            "filename_prefix": f"{out_prefix}/preview",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "trim_to_audio": False,
            "pingpong": False,
            "save_output": True,
        },
    }
    return wf


def run_stage1_with_watchdog(
    client: ComfyClient,
    workflow: dict[str, Any],
    *,
    step_key: str,
    total_watchdog_s: float = 600.0,
    ksampler_stall_s: float = 360.0,
) -> tuple[str, dict[str, Any]]:
    """Run Stage 1 with MPS swap-thrashing stall detection.

    If Stage 1 exceeds total_watchdog_s OR KSampler makes 0 step progress for
    ksampler_stall_s, interrupts ComfyUI, restarts it cleanly, and raises ComfyOOMError
    so the caller immediately falls back to 640x360.
    """
    queued = client.queue_prompt(workflow, step_key=step_key)
    prompt_id = queued["prompt_id"]
    client_id = queued["client_id"]

    t_start = time.monotonic()
    ksampler_start_t: float | None = None
    last_step_t: float | None = None
    last_step_val = 0
    current_node: str | None = None

    ws = None
    if websocket is not None:
        try:
            ws = websocket.create_connection(
                f"{client.ws_base_url}/ws?clientId={client_id}",
                timeout=2.0,
            )
        except Exception:
            ws = None

    def _trigger_mps_oom(reason: str) -> None:
        print(f"WATCHDOG [{step_key}]: {reason} — interrupting & restarting ComfyUI", flush=True)
        try:
            requests.post(f"{client.base_url}/interrupt", timeout=5.0)
        except Exception:
            pass
        restart_comfyui_server(client, cache_none=True)
        raise ComfyOOMError(reason, node_id="40", node_type="KSampler", step_key=step_key)

    try:
        while True:
            now = time.monotonic()
            if (now - t_start) > total_watchdog_s:
                _trigger_mps_oom(
                    f"Stage 1 exceeded {total_watchdog_s:.0f}s wall-clock limit "
                    f"(node={current_node}, steps={last_step_val})"
                )
            if (
                current_node == "40"
                and ksampler_start_t is not None
                and last_step_val == 0
                and (now - ksampler_start_t) > ksampler_stall_s
            ):
                _trigger_mps_oom(
                    f"KSampler made 0 progress for {now - ksampler_start_t:.0f}s "
                    "(MPS swap-thrashing OOM)"
                )
            if (
                current_node == "40"
                and last_step_t is not None
                and (now - last_step_t) > ksampler_stall_s
            ):
                _trigger_mps_oom(
                    f"KSampler stalled at step {last_step_val} for {now - last_step_t:.0f}s"
                )

            if ws is not None:
                try:
                    raw = ws.recv()
                    if isinstance(raw, str):
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        data = msg.get("data") or {}
                        if data.get("prompt_id") == prompt_id:
                            if mtype == "executing":
                                current_node = data.get("node")
                                if current_node == "40" and ksampler_start_t is None:
                                    ksampler_start_t = time.monotonic()
                                    last_step_t = ksampler_start_t
                                if current_node is None:
                                    hist = client.get_history(prompt_id)
                                    if hist is not None:
                                        err = client._parse_history_error(hist, workflow, step_key)
                                        if err is not None:
                                            client._record_failure(err)
                                            if err.is_oom:
                                                raise ComfyOOMError(
                                                    err.format_details(),
                                                    node_id=err.node_id,
                                                    node_type=err.node_type,
                                                    step_key=step_key,
                                                )
                                            raise ComfyNodeExecutionError(err)
                                        return prompt_id, hist
                            elif mtype == "progress":
                                val = int(data.get("value", 0))
                                mx = int(data.get("max", 0))
                                if val != last_step_val:
                                    last_step_val = val
                                    last_step_t = time.monotonic()
                                    print(
                                        f"  [{step_key}] node={current_node} progress {val}/{mx} "
                                        f"({time.monotonic() - t_start:.1f}s)",
                                        flush=True,
                                    )
                            elif mtype == "execution_error":
                                node_id = str(data.get("node_id", "unknown"))
                                node_type = str(
                                    data.get("node_type")
                                    or workflow.get(node_id, {}).get("class_type", "unknown")
                                )
                                exc_msg = str(data.get("exception_message", "Execution error"))
                                exc_type = str(data.get("exception_type", "ExecutionError"))
                                tb = data.get("traceback") or []
                                tb_text = "".join(tb) if isinstance(tb, list) else str(tb)
                                failure = NodeExecutionFailure(
                                    step_key=step_key,
                                    node_id=node_id,
                                    node_type=node_type,
                                    exception_type=exc_type,
                                    exception_message=exc_msg,
                                    traceback_text=tb_text,
                                    is_oom=is_oom_error(exc_msg) or is_oom_error(tb_text),
                                )
                                client._record_failure(failure)
                                if failure.is_oom:
                                    raise ComfyOOMError(
                                        failure.format_details(),
                                        node_id=node_id,
                                        node_type=node_type,
                                        step_key=step_key,
                                    )
                                raise ComfyNodeExecutionError(failure)
                except Exception as exc:
                    if isinstance(exc, (ComfyOOMError, ComfyNodeExecutionError)):
                        raise
            else:
                time.sleep(1.0)

            hist = client.get_history(prompt_id)
            if hist is not None:
                status = hist.get("status") or {}
                if status.get("completed") or status.get("status_str") in ("success", "error"):
                    err = client._parse_history_error(hist, workflow, step_key)
                    if err is not None:
                        client._record_failure(err)
                        if err.is_oom:
                            raise ComfyOOMError(
                                err.format_details(),
                                node_id=err.node_id,
                                node_type=err.node_type,
                                step_key=step_key,
                            )
                        raise ComfyNodeExecutionError(err)
                    return prompt_id, hist
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def build_facemesh_probe_workflow(
    *,
    frames_dir: Path,
    frame_count: int,
    width: int,
    out_prefix: str,
) -> dict[str, Any]:
    return {
        "1": {
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": str(frames_dir),
                "image_load_cap": frame_count,
                "skip_first_images": 0,
                "select_every_nth": 1,
            },
        },
        "2": {
            "class_type": "MediaPipe-FaceMeshPreprocessor",
            "inputs": {
                "image": ["1", 0],
                "max_faces": 10,
                "min_confidence": 0.45,
                "resolution": width,
            },
        },
        "3": {
            "class_type": "SaveImage",
            "inputs": {"images": ["2", 0], "filename_prefix": out_prefix},
        },
    }


def _count_mediapipe_face_frames(mesh_paths: list[Path]) -> int:
    """Count how many frames have MediaPipe face mesh contours (color [10, 200, 10])."""
    detected = 0
    for p in mesh_paths:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"))
            if arr.max() == 0:
                continue
            has_face = bool(np.any((arr[:, :, 1] >= 180) & (arr[:, :, 0] <= 30) & (arr[:, :, 2] <= 30)))
            if has_face:
                detected += 1
    return detected


def _fallback_head_region(shot_id: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Return (cx, cy, shape_w, shape_h) for KJNodes CreateShapeMask fallback."""
    if shot_id in ("4B", "5A", "8A"):
        return (int(width * 0.5), int(height * 0.42), int(width * 0.28), int(height * 0.34))
    return (int(width * 0.28), int(height * 0.40), int(width * 0.24), int(height * 0.30))


def build_facedetailer_workflow(
    *,
    shot: dict[str, Any],
    render_settings: dict[str, Any],
    frames_dir: Path,
    frame_count: int,
    width: int,
    height: int,
    out_prefix: str,
    use_kjnodes_fallback: bool,
    custom_mask_name: str | None = None,
    drop_size: int = 24,
) -> dict[str, Any]:
    fd = render_settings["face_detailer"]
    wf: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": render_settings["checkpoint"]},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": shot["prompt"], "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": shot["negative_prompt"], "clip": ["1", 1]},
        },
        "4": {
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": str(frames_dir),
                "image_load_cap": frame_count,
                "skip_first_images": 0,
                "select_every_nth": 1,
            },
        },
        "5": {
            "class_type": "ImpactImageBatchToImageList",
            "inputs": {"image": ["4", 0]},
        },
    }

    if not use_kjnodes_fallback:
        wf["10"] = {
            "class_type": "MediaPipe-FaceMeshPreprocessor",
            "inputs": {
                "image": ["4", 0],
                "max_faces": 10,
                "min_confidence": 0.45,
                "resolution": width,
            },
        }
        wf["11"] = {
            "class_type": "ImpactImageBatchToImageList",
            "inputs": {"image": ["10", 0]},
        }
        wf["12"] = {
            "class_type": "MediaPipeFaceMeshToSEGS",
            "inputs": {
                "image": ["11", 0],
                "crop_factor": 3.0,
                "bbox_fill": False,
                "crop_min_size": 32,
                "drop_size": int(drop_size),
                "dilation": int(fd["bbox_dilation"]),
                "face": True,
                "mouth": False,
                "left_eyebrow": False,
                "left_eye": False,
                "left_pupil": False,
                "right_eyebrow": False,
                "right_eye": False,
                "right_pupil": False,
            },
        }
        segs_ref = ["12", 0]
    else:
        if custom_mask_name is not None:
            wf["10"] = {
                "class_type": "LoadImage",
                "inputs": {"image": custom_mask_name},
            }
            mask_ref = ["10", 1]
        else:
            cx, cy, sw, sh = _fallback_head_region(shot["id"], width, height)
            wf["10"] = {
                "class_type": "CreateShapeMask",
                "inputs": {
                    "shape": "circle",
                    "frames": 1,
                    "location_x": cx,
                    "location_y": cy,
                    "grow": 0,
                    "frame_width": width,
                    "frame_height": height,
                    "shape_width": sw,
                    "shape_height": sh,
                },
            }
            mask_ref = ["10", 0]

        wf["12"] = {
            "class_type": "MaskToSEGS",
            "inputs": {
                "mask": mask_ref,
                "combined": False,
                "crop_factor": 2.0,
                "bbox_fill": False,
                "drop_size": 10,
                "contour_fill": False,
            },
        }
        segs_ref = ["12", 0]

    wf["20"] = {
        "class_type": "DetailerForEach",
        "inputs": {
            "image": ["5", 0],
            "segs": segs_ref,
            "model": ["1", 0],
            "clip": ["1", 1],
            "vae": ["1", 2],
            "guide_size": float(fd["guide_size"]),
            "guide_size_for": True,
            "max_size": float(fd["max_size"]),
            "seed": int(shot["seed"]),
            "steps": int(fd["steps"]),
            "cfg": float(fd["cfg"]),
            "sampler_name": fd["sampler_name"],
            "scheduler": fd["scheduler"],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "denoise": float(fd["denoise"]),
            "feather": int(fd["feather"]),
            "noise_mask": True,
            "force_inpaint": True,
            "wildcard": "",
            "cycle": int(fd["cycle"]),
        },
    }
    wf["21"] = {
        "class_type": "ImageListToImageBatch",
        "inputs": {"images": ["20", 0]},
    }
    wf["22"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["21", 0], "filename_prefix": f"{out_prefix}/frame"},
    }
    wf["23"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["21", 0],
            "frame_rate": float(render_settings["fps"]),
            "loop_count": 0,
            "filename_prefix": f"{out_prefix}/preview",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "trim_to_audio": False,
            "pingpong": False,
            "save_output": True,
        },
    }
    return wf


def _save_mask_png(path: Path, width: int, height: int, cx: int, cy: int, sw: int, sh: int) -> None:
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    draw.ellipse([cx - sw // 2, cy - sh // 2, cx + sw // 2, cy + sh // 2], fill=255)
    im.save(path, format="PNG")


def _build_frame_strip(frame_paths: list[Path], out_path: Path, cols: int = 4) -> None:
    if not frame_paths:
        return
    n = len(frame_paths)
    if n > 8:
        indices = [min(n - 1, int(round(i * (n - 1) / 7))) for i in range(8)]
    else:
        indices = list(range(n))
    sampled = [frame_paths[i] for i in indices]
    ims = [Image.open(p).convert("RGB") for p in sampled]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    pad = 8
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (24, 26, 32))
    for idx, im in enumerate(ims):
        r, c = divmod(idx, cols)
        canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    canvas.save(out_path, format="PNG")


def _collect_and_save_outputs(
    client: ComfyClient,
    history: dict[str, Any],
    frames_dir: Path,
    video_dest: Path,
) -> tuple[list[Path], Path | None]:
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    files = client.extract_output_files(history)
    png_items = [
        f for f in files if f["filename"].lower().endswith(".png") and f["node_id"] in ("42", "22")
    ]
    if not png_items:
        png_items = [f for f in files if f["filename"].lower().endswith(".png")]

    saved_frames: list[Path] = []
    for idx, item in enumerate(png_items):
        dest = frames_dir / f"frame_{idx:04d}.png"
        client.save_output_file(item, dest)
        saved_frames.append(dest)

    mp4_items = [f for f in files if f["filename"].lower().endswith(".mp4")]
    saved_mp4: Path | None = None
    if mp4_items:
        client.save_output_file(mp4_items[-1], video_dest)
        saved_mp4 = video_dest

    return saved_frames, saved_mp4


def compute_interframe_diffs(frame_paths: list[Path]) -> dict[str, Any]:
    """Compute mean/min/max pixel L1 diff (0..255 scale) between consecutive frames."""
    if len(frame_paths) < 2:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "diffs": []}
    prev = np.asarray(Image.open(frame_paths[0]).convert("RGB"), dtype=np.float32)
    diffs: list[float] = []
    for p in frame_paths[1:]:
        cur = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        diffs.append(round(float(np.mean(np.abs(cur - prev))), 4))
        prev = cur
    return {
        "mean": round(float(np.mean(diffs)), 4),
        "min": round(float(np.min(diffs)), 4),
        "max": round(float(np.max(diffs)), 4),
        "diffs": diffs,
    }


def render_single_shot(
    client: ComfyClient,
    shot: dict[str, Any],
    render_settings: dict[str, Any],
    dozer_ref_names: list[str],
    *,
    frames_override: int | None = None,
    pilot: bool = False,
    output_key_override: str | None = None,
    force_resolution: tuple[int, int] | None = None,
    skip_face_detailer: bool = False,
    stage1_watchdog_s: float = 600.0,
    ksampler_stall_s: float = 360.0,
    ipadapter_start_at: float = 0.0,
    ipadapter_end_at: float = 1.0,
    ipadapter_weight_type: str = "linear",
    ipadapter_embeds_scaling: str = "V only",
    fuse_method: str = "flat",
    motion_scale: float = 1.0,
    drop_size: int = 24,
) -> dict[str, Any]:
    shot_id = shot["id"]
    frames = int(frames_override or shot["frames"])
    if output_key_override:
        out_key = output_key_override
    else:
        out_key = f"{shot_id}_pilot{frames}" if pilot else shot_id
    shot_dir = PROJECT_DIR / "output" / "shots" / out_key
    shot_dir.mkdir(parents=True, exist_ok=True)

    res_candidates: list[tuple[int, int, bool]]
    if force_resolution is not None:
        w, h = force_resolution
        is_fb = (w, h) == (
            int(render_settings["oom_fallback_width"]),
            int(render_settings["oom_fallback_height"]),
        )
        res_candidates = [(w, h, is_fb)]
    else:
        res_candidates = [
            (int(render_settings["width"]), int(render_settings["height"]), False),
            (
                int(render_settings["oom_fallback_width"]),
                int(render_settings["oom_fallback_height"]),
                True,
            ),
        ]

    client.reset_step_failures()
    t_total_start = time.monotonic()

    width = res_candidates[0][0]
    height = res_candidates[0][1]
    oom_fallback_used = res_candidates[0][2]
    stage1_wf: dict[str, Any] = {}
    stage1_prompt_id = ""
    base_frames: list[Path] = []
    base_mp4: Path | None = None
    pose_video_name: str | None = None
    depth_image_name: str | None = None
    stage1_elapsed = 0.0

    with PeakMemoryTracker(client, interval_s=0.5) as mem_tracker:
        for attempt_idx, (w, h, is_fb) in enumerate(res_candidates):
            width, height, oom_fallback_used = w, h, is_fb
            pose_video_name = prepare_openpose_video(shot_id, frames, width, height)
            depth_image_name = prepare_depth_image(client, shot)

            stage1_wf = build_stage1_workflow(
                shot=shot,
                render_settings=render_settings,
                width=width,
                height=height,
                frames=frames,
                out_prefix=f"shots/{out_key}_base",
                dozer_ref_names=dozer_ref_names,
                pose_video_name=pose_video_name,
                depth_image_name=depth_image_name,
                ipadapter_start_at=ipadapter_start_at,
                ipadapter_end_at=ipadapter_end_at,
                ipadapter_weight_type=ipadapter_weight_type,
                ipadapter_embeds_scaling=ipadapter_embeds_scaling,
                fuse_method=fuse_method,
                motion_scale=motion_scale,
            )

            try:
                t_s1 = time.monotonic()
                stage1_prompt_id, hist1 = run_stage1_with_watchdog(
                    client,
                    stage1_wf,
                    step_key=f"shot:{out_key}:stage1:{width}x{height}",
                    total_watchdog_s=stage1_watchdog_s,
                    ksampler_stall_s=ksampler_stall_s,
                )
                stage1_elapsed = round(time.monotonic() - t_s1, 2)
                base_frames, base_mp4 = _collect_and_save_outputs(
                    client,
                    hist1,
                    shot_dir / "base_frames",
                    shot_dir / f"{out_key}_base.mp4",
                )
                break
            except ComfyOOMError as exc:
                try:
                    client.free_memory(unload_models=True, free_memory=True)
                except Exception:
                    pass
                if attempt_idx + 1 < len(res_candidates):
                    next_w, next_h, _ = res_candidates[attempt_idx + 1]
                    print(
                        f"OOM/MPS-stall on {out_key} at {width}x{height} ({exc}); "
                        f"falling back to {next_w}x{next_h}",
                        flush=True,
                    )
                    # Re-stage refs after ComfyUI restart inside watchdog
                    stage_dozer_refs(client)
                    continue
                raise

        if len(base_frames) != frames:
            raise RuntimeError(
                f"Expected {frames} base frames for {out_key}, got {len(base_frames)}"
            )

        # Free AnimateDiff/IPAdapter/CLIP-ViT-H before FaceDetailer on 16 GB RAM
        client.free_memory(unload_models=True, free_memory=True)

        face_fix_mode = "skipped"
        mediapipe_detected_frames = 0
        stage2_elapsed = 0.0
        stage2_wf: dict[str, Any] | None = None
        stage2_prompt_id: str | None = None
        final_frames_dir = shot_dir / "frames"
        final_mp4 = shot_dir / f"{out_key}.mp4"

        should_face_fix = bool(shot.get("face_fix", True)) and not skip_face_detailer
        if should_face_fix:
            probe_wf = build_facemesh_probe_workflow(
                frames_dir=shot_dir / "base_frames",
                frame_count=frames,
                width=width,
                out_prefix=f"shots/{out_key}_facemesh/mesh",
            )
            _, probe_hist = client.run_workflow(
                probe_wf,
                step_key=f"shot:{out_key}:facemesh_probe",
                timeout_s=300.0,
            )
            probe_dir = shot_dir / "facemesh_probe"
            if probe_dir.exists():
                shutil.rmtree(probe_dir)
            probe_dir.mkdir(parents=True, exist_ok=True)
            probe_files = [
                f
                for f in client.extract_output_files(probe_hist)
                if f["filename"].lower().endswith(".png")
            ]
            mesh_paths: list[Path] = []
            for idx, item in enumerate(probe_files):
                p = probe_dir / f"mesh_{idx:04d}.png"
                client.save_output_file(item, p)
                mesh_paths.append(p)

            mediapipe_detected_frames = _count_mediapipe_face_frames(mesh_paths)
            use_kjnodes_fallback = mediapipe_detected_frames == 0

            custom_mask_name: str | None = None
            custom_mask_src = PROJECT_DIR / "input" / "masks" / f"{shot_id}.png"
            if use_kjnodes_fallback:
                if custom_mask_src.exists():
                    custom_mask_name = client.upload_image(custom_mask_src, overwrite=True)["name"]
                    face_fix_mode = "user_mask"
                else:
                    cx, cy, sw, sh = _fallback_head_region(shot_id, width, height)
                    _save_mask_png(shot_dir / "fallback_mask.png", width, height, cx, cy, sw, sh)
                    face_fix_mode = "kjnodes_mask"
            else:
                face_fix_mode = "mediapipe"

            stage2_wf = build_facedetailer_workflow(
                shot=shot,
                render_settings=render_settings,
                frames_dir=shot_dir / "base_frames",
                frame_count=frames,
                width=width,
                height=height,
                out_prefix=f"shots/{out_key}_final",
                use_kjnodes_fallback=use_kjnodes_fallback,
                custom_mask_name=custom_mask_name,
                drop_size=drop_size,
            )

            t_s2 = time.monotonic()
            stage2_prompt_id, hist2 = client.run_workflow(
                stage2_wf,
                step_key=f"shot:{out_key}:facedetailer:{face_fix_mode}",
                timeout_s=900.0,
            )
            stage2_elapsed = round(time.monotonic() - t_s2, 2)
            final_frames, saved_mp4 = _collect_and_save_outputs(
                client, hist2, final_frames_dir, final_mp4
            )
            if len(final_frames) != frames:
                raise RuntimeError(
                    f"Expected {frames} detailed frames for {out_key}, got {len(final_frames)}"
                )
        else:
            if final_frames_dir.exists():
                shutil.rmtree(final_frames_dir)
            final_frames_dir.mkdir(parents=True, exist_ok=True)
            final_frames = []
            for src in base_frames:
                dst = final_frames_dir / src.name
                shutil.copy2(src, dst)
                final_frames.append(dst)
            if base_mp4 and base_mp4.exists():
                shutil.copy2(base_mp4, final_mp4)
                saved_mp4 = final_mp4
            else:
                saved_mp4 = None

        client.free_memory(unload_models=True, free_memory=True)
        mem_summary = mem_tracker.summary()

    post_free_mem = get_memory_snapshot(client)
    total_elapsed = round(time.monotonic() - t_total_start, 2)

    preview_grid = shot_dir / "preview_grid.png"
    _build_frame_strip(final_frames, preview_grid)
    interframe_diff = compute_interframe_diffs(final_frames)

    meta = {
        "shot_id": shot_id,
        "output_key": out_key,
        "pilot": pilot,
        "frames": frames,
        "width": width,
        "height": height,
        "oom_fallback_used": oom_fallback_used,
        "seed": int(shot["seed"]),
        "camera_lora": shot["camera_lora"],
        "motion_lora_file": shot.get("motion_lora_file"),
        "has_dozer": bool(shot.get("has_dozer")),
        "motion_settings": {
            "ipadapter_weight": float(render_settings["ipadapter_weight"]),
            "ipadapter_start_at": float(ipadapter_start_at),
            "ipadapter_end_at": float(ipadapter_end_at),
            "ipadapter_weight_type": ipadapter_weight_type,
            "ipadapter_embeds_scaling": ipadapter_embeds_scaling,
            "fuse_method": fuse_method,
            "motion_scale": float(motion_scale),
        },
        "interframe_diff": interframe_diff,
        "openpose_video": pose_video_name,
        "depth_image": depth_image_name,
        "face_fix_mode": face_fix_mode,
        "mediapipe_detected_frames": mediapipe_detected_frames,
        "stage1_duration_s": stage1_elapsed,
        "stage2_duration_s": stage2_elapsed,
        "total_duration_s": total_elapsed,
        "stage1_prompt_id": stage1_prompt_id,
        "stage2_prompt_id": stage2_prompt_id,
        "frames_dir": str(final_frames_dir.relative_to(PROJECT_DIR)),
        "base_frames_dir": str((shot_dir / "base_frames").relative_to(PROJECT_DIR)),
        "video_path": str(saved_mp4.relative_to(PROJECT_DIR)) if saved_mp4 else None,
        "preview_grid_path": str(preview_grid.relative_to(PROJECT_DIR)),
        "memory_summary": mem_summary,
        "post_free_memory": post_free_mem,
        "workflows": {
            "stage1": stage1_wf,
            "stage2": stage2_wf,
        },
    }
    meta_path = shot_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Render shots via local ComfyUI API")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--shot", help="Render a single shot ID (e.g., 1B)")
    group.add_argument("--shots", nargs="+", help="Render specific shot IDs")
    group.add_argument("--all", action="store_true", help="Render all 16 shots in scenes.json")
    parser.add_argument("--frames", type=int, default=None, help="Override frame count (e.g. 16 for 1B pilot)")
    parser.add_argument("--pilot", action="store_true", help="Store output under <id>_pilot<frames>")
    parser.add_argument("--output-key", default=None, help="Explicit output subdirectory name under output/shots/")
    parser.add_argument(
        "--test-motion",
        action="store_true",
        help="Test motion fix into <id>_motion_test (start_at=0.25, style transfer, pyramid fuse, scale_multival=1.25)",
    )
    parser.add_argument("--ipadapter-start-at", type=float, default=None)
    parser.add_argument("--ipadapter-end-at", type=float, default=None)
    parser.add_argument("--ipadapter-weight-type", default=None)
    parser.add_argument("--ipadapter-embeds-scaling", default=None)
    parser.add_argument("--fuse-method", default=None)
    parser.add_argument("--motion-scale", type=float, default=None)
    parser.add_argument("--drop-size", type=int, default=24, help="MediaPipeFaceMeshToSEGS drop_size (default 24)")
    parser.add_argument("--resolution", help="Force WxH resolution (e.g. 640x360)")
    parser.add_argument("--skip-face-detailer", action="store_true", help="Skip Stage 2 FaceDetailer")
    parser.add_argument("--force", action="store_true", help="Re-render shots even if already completed")
    parser.add_argument(
        "--no-restart-between-shots",
        action="store_true",
        help="Do not restart ComfyUI between shots (not recommended on 16 GB RAM)",
    )
    parser.add_argument(
        "--stage1-watchdog",
        type=float,
        default=600.0,
        help="Max Stage 1 wall-clock seconds before MPS swap-stall OOM fallback (default 600s)",
    )
    parser.add_argument(
        "--ksampler-stall",
        type=float,
        default=360.0,
        help="Max KSampler zero-progress seconds before MPS swap-stall OOM fallback (default 360s)",
    )
    args = parser.parse_args()

    scenes_path = PROJECT_DIR / "scenes.json"
    if not scenes_path.exists():
        raise FileNotFoundError(f"Missing {scenes_path}; run scripts/build_scenes.py first")
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
    render_settings = scenes["render_settings"]
    shots_by_id = {s["id"]: s for s in scenes["shots"]}

    if args.shot:
        target_ids = [args.shot]
    elif args.shots:
        target_ids = list(args.shots)
    else:
        target_ids = [s["id"] for s in scenes["shots"]]

    for sid in target_ids:
        if sid not in shots_by_id:
            raise ValueError(f"Unknown shot ID {sid!r}. Valid IDs: {list(shots_by_id.keys())}")

    force_res: tuple[int, int] | None = None
    if args.resolution:
        w_s, h_s = args.resolution.lower().split("x", 1)
        force_res = (int(w_s), int(h_s))

    if args.test_motion and not args.shot:
        raise ValueError("--test-motion must be used with --shot <id>")

    ip_start = 0.25 if args.test_motion else 0.0
    ip_end = 1.0
    ip_wtype = "style transfer" if args.test_motion else "linear"
    ip_scaling = "V only"
    fuse_method = "pyramid" if args.test_motion else "flat"
    motion_scale = 1.25 if args.test_motion else 1.0

    if args.ipadapter_start_at is not None:
        ip_start = args.ipadapter_start_at
    if args.ipadapter_end_at is not None:
        ip_end = args.ipadapter_end_at
    if args.ipadapter_weight_type is not None:
        ip_wtype = args.ipadapter_weight_type
    if args.ipadapter_embeds_scaling is not None:
        ip_scaling = args.ipadapter_embeds_scaling
    if args.fuse_method is not None:
        fuse_method = args.fuse_method
    if args.motion_scale is not None:
        motion_scale = args.motion_scale

    out_key_override = args.output_key
    if args.test_motion and not out_key_override:
        out_key_override = f"{args.shot}_motion_test"

    # Filter already-completed shots when not --force
    pending_ids: list[str] = []
    for sid in target_ids:
        if not args.force:
            done, reason = is_shot_complete(
                shots_by_id[sid],
                pilot=args.pilot,
                frames_override=args.frames,
                output_key_override=out_key_override if len(target_ids) == 1 else None,
            )
            if done:
                print(f"Skipping {sid}: already completed ({reason})", flush=True)
                continue
        pending_ids.append(sid)

    if not pending_ids:
        print("All requested shots are already complete.", flush=True)
        return 0

    client = ComfyClient()
    stats = ensure_comfyui_running(client, cache_none=True)
    print(
        f"ComfyUI ready: version={stats['system'].get('comfyui_version')} "
        f"device={stats['devices'][0].get('name')}",
        flush=True,
    )
    verify_required_nodes(client)
    dozer_refs = stage_dozer_refs(client)
    print(f"Verified required nodes & staged Dozer refs: {dozer_refs}", flush=True)

    for idx, sid in enumerate(pending_ids):
        shot = shots_by_id[sid]
        if idx > 0 and not args.no_restart_between_shots:
            restart_comfyui_server(client, cache_none=True)
            dozer_refs = stage_dozer_refs(client)

        print(
            f"\n=== Rendering shot {sid} ({idx + 1}/{len(pending_ids)} pending, "
            f"frames={args.frames or shot['frames']}, pilot={args.pilot}, "
            f"out={out_key_override or sid}) ===",
            flush=True,
        )
        meta = render_single_shot(
            client,
            shot,
            render_settings,
            dozer_refs,
            frames_override=args.frames,
            pilot=args.pilot,
            output_key_override=out_key_override if len(target_ids) == 1 else None,
            force_resolution=force_res,
            skip_face_detailer=args.skip_face_detailer,
            stage1_watchdog_s=args.stage1_watchdog,
            ksampler_stall_s=args.ksampler_stall,
            ipadapter_start_at=ip_start,
            ipadapter_end_at=ip_end,
            ipadapter_weight_type=ip_wtype,
            ipadapter_embeds_scaling=ip_scaling,
            fuse_method=fuse_method,
            motion_scale=motion_scale,
            drop_size=args.drop_size,
        )
        diff = meta.get("interframe_diff", {})
        print(
            f"Completed {meta['output_key']}: {meta['width']}x{meta['height']}, "
            f"{meta['frames']} frames, face_fix={meta['face_fix_mode']} "
            f"(mediapipe_frames={meta['mediapipe_detected_frames']}), "
            f"diff_mean={diff.get('mean')} (min={diff.get('min')}, max={diff.get('max')}), "
            f"stage1={meta['stage1_duration_s']}s, stage2={meta['stage2_duration_s']}s, "
            f"total={meta['total_duration_s']}s, "
            f"oom_fb={meta['oom_fallback_used']}, "
            f"peak_rss={meta['memory_summary'].get('peak_comfy_rss_mb')} MB, "
            f"min_free_ram={meta['memory_summary'].get('min_comfy_ram_free_mb')} MB",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
