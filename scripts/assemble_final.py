#!/usr/bin/env python3
"""Phase 4: Chunked 3x VFI, last-frame repeat, 1080p Lanczos resize, KJNodes
captions/overlays, audio mux, and VideoHelperSuite H.264 MP4 export.

Memory-safety invariant (16 GB unified memory):
- Never materialize all 1440 x 1920x1080 float32 frames in one tensor.
- Run RIFE/FILM 3x VFI per shot (28 -> 82 -> 84 or 32 -> 94 -> 96 frames),
  call POST /free between shots.
- Resize (ImageResizeKJv2 lanczos -> 1920x1080) and burn KJNodes captions +
  4A/5A overlays in sub-chunks of <= 48 frames aligned to exact global 24 fps
  cue boundaries, persisting PNGs to output/interpolated/final_frames/ and
  calling POST /free after every chunk.
- Stream the 1440 PNGs + validated 60.0s audio through VHS_LoadImagesPath +
  VHS_BatchManager -> VHS_VideoCombine (video/h264-mp4, 24 fps) and move the
  output atomically to output/weakest_soldier.mp4.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import imageio_ffmpeg
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from comfy_client import (  # noqa: E402
    ComfyClient,
    ComfyClientError,
    ComfyNodeExecutionError,
    ComfyOOMError,
    NodeExecutionFailure,
    PeakMemoryTracker,
    is_oom_error,
)

TARGET_FPS = 24
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
TOTAL_FRAMES_FINAL = 1440
TOTAL_DURATION_S = 60.0
DEFAULT_CHUNK_SIZE = 48
DEFAULT_VHS_BATCH_SIZE = 48
AUDIO_TOLERANCE_S = 0.05

# Exact 16 timed caption cues from SPEC.md Section 7.5
CAPTION_SPECS: list[tuple[float, float, str]] = [
    (0.0, 4.0, "Narrator: Humanity sent its bravest to the front."),
    (4.0, 7.0, "Narrator: The rest of us went too."),
    (7.0, 11.0, "Narrator: And then there was Dozer."),
    (11.0, 15.0, "Dozer: Someone has to guard the back."),
    (15.0, 19.0, "Narrator: He marched forty kilometres without taking a step."),
    (19.0, 24.0, "Dozer: My legs are saving themselves for later."),
    (24.0, 27.5, "Dozer: Step one. Hold a map."),
    (27.5, 31.0, "Officer: Good man. Keep studying."),
    (31.0, 37.0, "Dozer: Now it's an emergency."),
    (37.0, 41.5, "Narrator: Looking for electricity, he went further back than anyone."),
    (41.5, 45.0, "Dozer: Now that is a power bank."),
    (45.0, 49.5, "Narrator: For five whole seconds, he worked."),
    (49.5, 52.0, "Dozer: Ahh. Charging."),
    (52.0, 54.5, "General: From today, you lead from the front!"),
    (54.5, 57.0, "Dozer: Then everyone, about turn."),
    (57.0, 60.0, "Narrator: Humanity's weakest soldier. Still undefeated."),
]

# Shot-scoped on-screen overlays (4A and 5A)
OVERLAY_SPECS: dict[str, dict[str, Any]] = {
    "4A": {
        "text": "SEARCH: how to look busy in a war",
        "start_s": 22.0,
        "end_s": 26.0,
        "box_x": 56,
        "box_y": 40,
        "box_w": 960,
        "box_h": 76,
        "font_size": 34,
        "font_color": "white",
        "box_opacity": 0.74,
    },
    "5A": {
        "text": "BATTERY 2%",
        "start_s": 30.0,
        "end_s": 33.5,
        "box_x": 1524,
        "box_y": 40,
        "box_w": 340,
        "box_h": 76,
        "font_size": 36,
        "font_color": "#FF4444",
        "box_opacity": 0.80,
    },
}

REQUIRED_PHASE4_NODES = [
    "RIFE VFI",
    "FILM VFI",
    "ImageResizeKJv2",
    "CreateTextMask",
    "ImageCompositeMasked",
    "EmptyImage",
    "SolidMask",
    "SaveImage",
    "VHS_LoadImagesPath",
    "VHS_BatchManager",
    "VHS_LoadAudio",
    "VHS_VideoCombine",
]


@dataclass(frozen=True)
class CaptionCue:
    index: int
    start_s: float
    end_s: float
    start_frame: int  # inclusive
    end_frame: int    # exclusive
    text: str


@dataclass(frozen=True)
class OverlayCue:
    shot_id: str
    start_s: float
    end_s: float
    start_frame: int  # inclusive
    end_frame: int    # exclusive
    text: str
    box_x: int
    box_y: int
    box_w: int
    box_h: int
    font_size: int
    font_color: str
    box_opacity: float


@dataclass(frozen=True)
class ShotTimeline:
    shot_id: str
    shot_number: int
    frames_8fps: int
    target_frames_24fps: int
    start_s: float
    end_s: float
    start_frame: int  # inclusive
    end_frame: int    # exclusive


@dataclass(frozen=True)
class RenderChunk:
    chunk_index: int
    shot_id: str
    global_start: int  # inclusive
    global_end: int    # exclusive
    caption_text: str | None
    overlay: OverlayCue | None
    frame_paths: tuple[Path, ...]


def build_caption_cues(fps: int = TARGET_FPS) -> list[CaptionCue]:
    """Convert CAPTION_SPECS into exact global 24 fps frame intervals [start, end)."""
    cues: list[CaptionCue] = []
    for idx, (start_s, end_s, text) in enumerate(CAPTION_SPECS):
        start_f = int(round(start_s * fps))
        end_f = int(round(end_s * fps))
        if end_f <= start_f:
            raise ValueError(f"Invalid caption interval [{start_f}, {end_f}) for {text!r}")
        cues.append(
            CaptionCue(
                index=idx,
                start_s=start_s,
                end_s=end_s,
                start_frame=start_f,
                end_frame=end_f,
                text=text,
            )
        )
    # Invariant check: exact gapless partition of [0, 1440)
    if cues[0].start_frame != 0 or cues[-1].end_frame != TOTAL_FRAMES_FINAL:
        raise ValueError(
            f"Caption cues must span [0, {TOTAL_FRAMES_FINAL}), got [{cues[0].start_frame}, {cues[-1].end_frame})"
        )
    for a, b in zip(cues, cues[1:]):
        if a.end_frame != b.start_frame:
            raise ValueError(
                f"Caption gap/overlap between cue {a.index} ({a.end_frame}) and {b.index} ({b.start_frame})"
            )
    return cues


def build_shot_timelines(shots: list[dict[str, Any]], fps: int = TARGET_FPS) -> list[ShotTimeline]:
    """Build exact global 24 fps frame intervals for all 16 shots."""
    timelines: list[ShotTimeline] = []
    cursor = 0
    for shot in shots:
        sid = str(shot["id"])
        f8 = int(shot["frames"])
        f24 = int(shot["target_frames_24fps"])
        expected_f24 = f8 * 3
        if f24 != expected_f24:
            raise ValueError(
                f"Shot {sid} target_frames_24fps={f24} != frames*3 ({expected_f24})"
            )
        start_f = cursor
        end_f = cursor + f24
        timelines.append(
            ShotTimeline(
                shot_id=sid,
                shot_number=int(shot["shot_number"]),
                frames_8fps=f8,
                target_frames_24fps=f24,
                start_s=float(shot["start_s"]),
                end_s=float(shot["end_s"]),
                start_frame=start_f,
                end_frame=end_f,
            )
        )
        cursor = end_f
    if cursor != TOTAL_FRAMES_FINAL:
        raise ValueError(f"Total 24fps frames across shots must equal {TOTAL_FRAMES_FINAL}, got {cursor}")
    return timelines


def build_overlay_cues(timelines: list[ShotTimeline], fps: int = TARGET_FPS) -> list[OverlayCue]:
    """Resolve shot-scoped overlays (4A, 5A) against shot timelines."""
    by_id = {t.shot_id: t for t in timelines}
    overlays: list[OverlayCue] = []
    for sid, spec in OVERLAY_SPECS.items():
        if sid not in by_id:
            raise ValueError(f"Overlay references unknown shot ID {sid!r}")
        tl = by_id[sid]
        start_f = int(round(float(spec["start_s"]) * fps))
        end_f = int(round(float(spec["end_s"]) * fps))
        if start_f != tl.start_frame or end_f != tl.end_frame:
            raise ValueError(
                f"Overlay {sid} frame range [{start_f}, {end_f}) != shot timeline [{tl.start_frame}, {tl.end_frame})"
            )
        overlays.append(
            OverlayCue(
                shot_id=sid,
                start_s=float(spec["start_s"]),
                end_s=float(spec["end_s"]),
                start_frame=start_f,
                end_frame=end_f,
                text=str(spec["text"]),
                box_x=int(spec["box_x"]),
                box_y=int(spec["box_y"]),
                box_w=int(spec["box_w"]),
                box_h=int(spec["box_h"]),
                font_size=int(spec["font_size"]),
                font_color=str(spec["font_color"]),
                box_opacity=float(spec["box_opacity"]),
            )
        )
    return overlays


def plan_render_chunks(
    timelines: list[ShotTimeline],
    captions: list[CaptionCue],
    overlays: list[OverlayCue],
    shot_frame_map: dict[str, list[Path]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> list[RenderChunk]:
    """Split each shot into contiguous sub-chunks of <= chunk_size frames where
    (caption_text, overlay) is constant across every frame in the chunk.
    """
    if chunk_size < 1 or chunk_size > DEFAULT_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be in 1..{DEFAULT_CHUNK_SIZE}, got {chunk_size}")

    def _caption_for(frame_idx: int) -> str | None:
        for cue in captions:
            if cue.start_frame <= frame_idx < cue.end_frame:
                return cue.text
        return None

    def _overlay_for(frame_idx: int) -> OverlayCue | None:
        for ov in overlays:
            if ov.start_frame <= frame_idx < ov.end_frame:
                return ov
        return None

    chunks: list[RenderChunk] = []
    chunk_idx = 0
    for tl in timelines:
        frames = shot_frame_map[tl.shot_id]
        if len(frames) != tl.target_frames_24fps:
            raise RuntimeError(
                f"Shot {tl.shot_id} expected {tl.target_frames_24fps} 24fps frames, found {len(frames)}"
            )

        # Collect all boundary points inside (tl.start_frame, tl.end_frame)
        cuts = {tl.start_frame, tl.end_frame}
        for cue in captions:
            if tl.start_frame < cue.start_frame < tl.end_frame:
                cuts.add(cue.start_frame)
            if tl.start_frame < cue.end_frame < tl.end_frame:
                cuts.add(cue.end_frame)
        for ov in overlays:
            if tl.start_frame < ov.start_frame < tl.end_frame:
                cuts.add(ov.start_frame)
            if tl.start_frame < ov.end_frame < tl.end_frame:
                cuts.add(ov.end_frame)

        sorted_cuts = sorted(cuts)
        for seg_start, seg_end in zip(sorted_cuts, sorted_cuts[1:]):
            cur = seg_start
            while cur < seg_end:
                sub_end = min(cur + chunk_size, seg_end)
                local_start = cur - tl.start_frame
                local_end = sub_end - tl.start_frame
                cap = _caption_for(cur)
                ov = _overlay_for(cur)
                # Verify invariance across the chunk
                for f_idx in range(cur, sub_end):
                    if _caption_for(f_idx) != cap or _overlay_for(f_idx) != ov:
                        raise AssertionError(f"Chunk boundary bug at global frame {f_idx}")
                chunks.append(
                    RenderChunk(
                        chunk_index=chunk_idx,
                        shot_id=tl.shot_id,
                        global_start=cur,
                        global_end=sub_end,
                        caption_text=cap,
                        overlay=ov,
                        frame_paths=tuple(frames[local_start:local_end]),
                    )
                )
                chunk_idx += 1
                cur = sub_end

    # Invariant: chunks cover [0, 1440) contiguously with no gaps/overlaps
    if not chunks or chunks[0].global_start != 0 or chunks[-1].global_end != TOTAL_FRAMES_FINAL:
        raise AssertionError("Render chunks do not span [0, 1440)")
    for a, b in zip(chunks, chunks[1:]):
        if a.global_end != b.global_start:
            raise AssertionError(f"Chunk discontinuity: {a.global_end} != {b.global_start}")
    return chunks


def ensure_comfyui_running(client: ComfyClient) -> dict[str, Any]:
    """Check /system_stats; if unreachable, launch scripts/launch_comfyui.sh and wait."""
    if client.is_healthy():
        return client.get_system_stats()

    launch_script = SCRIPT_DIR / "launch_comfyui.sh"
    if not launch_script.exists():
        raise RuntimeError(f"ComfyUI is not running and {launch_script} was not found")

    log_dir = PROJECT_DIR / "output"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "comfyui_server.log"
    print(f"ComfyUI not responding on {client.base_url}; launching {launch_script} ...")
    with log_path.open("ab") as log_fh:
        subprocess.Popen(
            ["/bin/zsh", str(launch_script)],
            cwd=str(PROJECT_DIR),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return client.wait_for_ready(timeout_s=90.0, poll_interval_s=1.5)


def verify_required_nodes_and_font(
    client: ComfyClient, *, skip_audio: bool = False
) -> tuple[dict[str, Any], str]:
    """Verify all Phase 4 nodes exist in /object_info and select a verified KJNodes font."""
    info = client.get_object_info()
    required = [
        n for n in REQUIRED_PHASE4_NODES if not (skip_audio and n == "VHS_LoadAudio")
    ]
    missing = [n for n in required if n not in info]
    if missing:
        raise RuntimeError(f"ComfyUI /object_info missing Phase 4 nodes: {missing}")

    font_choices = (
        info["CreateTextMask"]
        .get("input", {})
        .get("required", {})
        .get("font", [[]])[0]
    )
    if not font_choices:
        raise RuntimeError("CreateTextMask /object_info reported no available fonts")

    preferred_fonts = [
        "TTNorms-Black.otf",
        "FreeMono.ttf",
        "FreeMonoBoldOblique.otf",
    ]
    chosen_font = next((f for f in preferred_fonts if f in font_choices), font_choices[0])
    return info, str(chosen_font)


def check_shot_preconditions(
    timelines: list[ShotTimeline],
    *,
    skip_vfi: bool = False,
) -> dict[str, list[Path]]:
    """Verify all 16 output/shots/<id>/frames/ directories exist with exact 8fps frame counts."""
    missing_shots: list[str] = []
    incomplete_shots: list[str] = []
    shot_inputs: dict[str, list[Path]] = {}

    for tl in timelines:
        frames_dir = PROJECT_DIR / "output" / "shots" / tl.shot_id / "frames"
        if not frames_dir.is_dir():
            missing_shots.append(f"{tl.shot_id} ({frames_dir})")
            continue
        pngs = sorted(p for p in frames_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0)
        if len(pngs) != tl.frames_8fps:
            incomplete_shots.append(
                f"{tl.shot_id} (expected {tl.frames_8fps} PNGs, found {len(pngs)})"
            )
            continue
        shot_inputs[tl.shot_id] = pngs

    if not skip_vfi and (missing_shots or incomplete_shots):
        parts = ["Phase 4 precondition failed — not all 16 shot frame directories are ready:"]
        if missing_shots:
            parts.append("  Missing directories: " + ", ".join(missing_shots))
        if incomplete_shots:
            parts.append("  Incomplete frame counts: " + ", ".join(incomplete_shots))
        raise FileNotFoundError("\n".join(parts))
    return shot_inputs


def probe_audio_duration_pyav(audio_path: Path) -> dict[str, Any]:
    """Probe audio duration, sample rate, channels, and codec via PyAV."""
    with av.open(str(audio_path)) as container:
        a_streams = [s for s in container.streams if s.type == "audio"]
        if not a_streams:
            raise ValueError(f"No audio stream found in {audio_path}")
        stream = a_streams[0]
        duration_s: float | None = None
        if stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_s = float(container.duration / av.time_base)

        if duration_s is None or duration_s <= 0:
            # Decode frames to compute exact sample duration
            total_samples = 0
            sr = stream.codec_context.sample_rate or 44100
            for frame in container.decode(stream):
                total_samples += frame.samples
                if frame.sample_rate:
                    sr = frame.sample_rate
            duration_s = total_samples / float(sr)

        return {
            "path": str(audio_path),
            "codec": stream.codec_context.name,
            "sample_rate": int(stream.codec_context.sample_rate or 0),
            "channels": int(stream.codec_context.channels or 0),
            "duration_s": round(float(duration_s), 6),
        }


def prepare_audio_track(
    voice_path: Path,
    interpolated_dir: Path,
) -> dict[str, Any]:
    """Validate audio/voice.m4a exists and normalize to exact 60.000s if |dur - 60.0| > 0.05s."""
    if not voice_path.is_file() or voice_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"PAUSE_FOR_AUDIO: Required voiceover file is missing or empty: {voice_path}\n"
            f"Please place your 60.0s voiceover track at '{voice_path}' and re-run scripts/assemble_final.py."
        )

    probe = probe_audio_duration_pyav(voice_path)
    orig_dur = float(probe["duration_s"])
    deviation_s = round(orig_dur - TOTAL_DURATION_S, 6)
    normalized = False
    used_path = voice_path

    if abs(deviation_s) > AUDIO_TOLERANCE_S:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        out_wav = interpolated_dir / "voice_60s.wav"
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = out_wav.with_name("voice_60s.tmp.wav")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-i",
            str(voice_path),
            "-af",
            f"apad=whole_dur={TOTAL_DURATION_S:.3f}",
            "-t",
            f"{TOTAL_DURATION_S:.3f}",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to normalize {voice_path} to 60.000s via imageio-ffmpeg:\n{proc.stderr}"
            )
        tmp_wav.replace(out_wav)
        used_path = out_wav
        normalized = True
        norm_probe = probe_audio_duration_pyav(out_wav)
        used_duration_s = norm_probe["duration_s"]
    else:
        used_duration_s = orig_dur

    return {
        "source_path": str(voice_path.relative_to(PROJECT_DIR)),
        "used_path": str(used_path.relative_to(PROJECT_DIR)),
        "used_abs_path": str(used_path.resolve()),
        "original_duration_s": orig_dur,
        "used_duration_s": used_duration_s,
        "deviation_from_60s": deviation_s,
        "normalized_to_60s": normalized,
        "source_probe": probe,
    }


def build_vfi_workflow(
    frames_dir: Path,
    *,
    backend: str,
    multiplier: int = 3,
    out_prefix: str,
) -> dict[str, Any]:
    """Build a ComfyUI workflow for 3x RIFE VFI or FILM VFI."""
    wf: dict[str, Any] = {
        "1": {
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": str(frames_dir.resolve()),
                "image_load_cap": 0,
                "skip_first_images": 0,
                "select_every_nth": 1,
            },
        },
    }
    if backend == "rife":
        wf["2"] = {
            "class_type": "RIFE VFI",
            "inputs": {
                "ckpt_name": "rife49.pth",
                "frames": ["1", 0],
                "clear_cache_after_n_frames": 10,
                "multiplier": multiplier,
                "fast_mode": True,
                "ensemble": True,
                "scale_factor": 1.0,
                "dtype": "float32",
                "torch_compile": False,
                "batch_size": 1,
            },
        }
    elif backend == "film":
        wf["2"] = {
            "class_type": "FILM VFI",
            "inputs": {
                "ckpt_name": "film_net_fp32.pt",
                "frames": ["1", 0],
                "clear_cache_after_n_frames": 10,
                "multiplier": multiplier,
            },
        }
    else:
        raise ValueError(f"Unsupported VFI backend: {backend!r}")

    wf["3"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["2", 0],
            "filename_prefix": out_prefix,
        },
    }
    return wf


def _check_vfi_frames_quality(frame_paths: list[Path]) -> tuple[bool, str]:
    """Lightweight sanity check that interpolated frames are non-empty and not smeared/corrupted."""
    if not frame_paths:
        return False, "No interpolated frames returned"
    try:
        import numpy as np
        for p in (frame_paths[0], frame_paths[len(frame_paths) // 2], frame_paths[-1]):
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            if arr.size == 0 or not np.isfinite(arr).all():
                return False, f"Non-finite pixel values in {p.name}"
            if float(arr.std()) < 1.0:
                return False, f"Near-flat/corrupted image std={arr.std():.3f} in {p.name}"
    except Exception as exc:
        return False, f"Quality inspection failed: {exc}"
    return True, "ok"


def _collect_saved_pngs(
    client: ComfyClient,
    history_entry: dict[str, Any],
    dest_dir: Path,
) -> list[Path]:
    """Save output PNGs from a ComfyUI SaveImage history entry sequentially into dest_dir."""
    files = [
        f
        for f in client.extract_output_files(history_entry)
        if f["filename"].lower().endswith(".png")
    ]
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, item in enumerate(files):
        out_path = dest_dir / f"frame_{idx:04d}.png"
        client.save_output_file(item, out_path)
        saved.append(out_path)
    return saved


def select_vfi_backend(
    client: ComfyClient,
    sample_frames_dir: Path,
    tmp_root: Path,
    requested_vfi: str,
) -> tuple[str, str | None]:
    """Run a 2-frame pre-Phase-4 VFI smoke test when requested_vfi == 'auto'."""
    if requested_vfi in ("rife", "film"):
        return requested_vfi, None

    smoke_in = tmp_root / "_vfi_smoke_in"
    smoke_out = tmp_root / "_vfi_smoke_out"
    for d in (smoke_in, smoke_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    src_pngs = sorted(sample_frames_dir.glob("*.png"))[:2]
    if len(src_pngs) < 2:
        raise RuntimeError(f"Need >=2 PNGs for VFI smoke test in {sample_frames_dir}")
    for idx, src in enumerate(src_pngs):
        shutil.copy2(src, smoke_in / f"frame_{idx:04d}.png")

    try:
        wf = build_vfi_workflow(
            smoke_in,
            backend="rife",
            multiplier=3,
            out_prefix="interpolated/vfi_smoke_rife",
        )
        _, hist = client.run_workflow(wf, step_key="phase4:vfi_smoke:rife", timeout_s=180.0)
        out_pngs = _collect_saved_pngs(client, hist, smoke_out)
        if len(out_pngs) != 4:
            raise RuntimeError(f"Expected 4 frames from 2-frame 3x RIFE smoke test, got {len(out_pngs)}")
        ok, reason = _check_vfi_frames_quality(out_pngs)
        if not ok:
            raise RuntimeError(f"RIFE quality check failed: {reason}")
        return "rife", None
    except Exception as exc:
        reason = f"RIFE smoke test failed/flagged ({exc}); falling back to FILM VFI"
        print(f"[Phase 4] {reason}")
        client.free_memory(unload_models=True, free_memory=True)
        wf_film = build_vfi_workflow(
            smoke_in,
            backend="film",
            multiplier=3,
            out_prefix="interpolated/vfi_smoke_film",
        )
        _, hist_film = client.run_workflow(wf_film, step_key="phase4:vfi_smoke:film", timeout_s=180.0)
        out_film = _collect_saved_pngs(client, hist_film, smoke_out)
        if len(out_film) != 4:
            raise RuntimeError(f"FILM VFI fallback smoke test failed (got {len(out_film)} frames)")
        return "film", reason
    finally:
        client.free_memory(unload_models=True, free_memory=True)
        for d in (smoke_in, smoke_out):
            if d.exists():
                shutil.rmtree(d)


def interpolate_and_repeat_shot(
    client: ComfyClient,
    tl: ShotTimeline,
    *,
    vfi_backend: str,
    allow_auto_fallback: bool,
    interpolated_shots_dir: Path,
) -> tuple[list[Path], str, str | None]:
    """Run 3x VFI on one shot and repeat its last frame 2 times (82->84 or 94->96)."""
    src_dir = PROJECT_DIR / "output" / "shots" / tl.shot_id / "frames"
    dest_dir = interpolated_shots_dir / tl.shot_id / "frames"
    expected_vfi_count = (tl.frames_8fps - 1) * 3 + 1  # 28->82, 32->94
    fallback_note: str | None = None
    active_backend = vfi_backend

    def _run_one(backend_name: str) -> list[Path]:
        wf = build_vfi_workflow(
            src_dir,
            backend=backend_name,
            multiplier=3,
            out_prefix=f"interpolated/{tl.shot_id}_{backend_name}/frame",
        )
        _, hist = client.run_workflow(
            wf,
            step_key=f"phase4:vfi:{tl.shot_id}:{backend_name}",
            timeout_s=600.0,
        )
        return _collect_saved_pngs(client, hist, dest_dir)

    try:
        vfi_frames = _run_one(active_backend)
        ok, q_reason = _check_vfi_frames_quality(vfi_frames)
        if not ok:
            raise RuntimeError(q_reason)
    except Exception as exc:
        if active_backend == "rife" and allow_auto_fallback:
            fallback_note = f"Shot {tl.shot_id}: RIFE failed ({exc}); fell back to FILM VFI"
            print(f"[Phase 4] {fallback_note}")
            client.free_memory(unload_models=True, free_memory=True)
            active_backend = "film"
            vfi_frames = _run_one("film")
            ok, q_reason = _check_vfi_frames_quality(vfi_frames)
            if not ok:
                raise RuntimeError(f"FILM fallback failed on {tl.shot_id}: {q_reason}")
        else:
            raise

    if len(vfi_frames) != expected_vfi_count:
        raise RuntimeError(
            f"Shot {tl.shot_id} ({active_backend}): expected {expected_vfi_count} VFI frames, got {len(vfi_frames)}"
        )

    # Repeat final frame 2 times so 82 -> 84 and 94 -> 96
    last_frame = vfi_frames[-1]
    needed_repeats = tl.target_frames_24fps - len(vfi_frames)
    if needed_repeats != 2:
        raise AssertionError(
            f"Expected exactly 2 tail repeats for {tl.shot_id}, got {needed_repeats}"
        )
    for rep_idx in range(needed_repeats):
        frame_idx = len(vfi_frames) + rep_idx
        dst = dest_dir / f"frame_{frame_idx:04d}.png"
        shutil.copy2(last_frame, dst)
        vfi_frames.append(dst)

    client.free_memory(unload_models=True, free_memory=True)
    return vfi_frames, active_backend, fallback_note


def build_chunk_resize_caption_workflow(
    chunk_dir: Path,
    *,
    caption_text: str | None,
    overlay: OverlayCue | None,
    font_name: str,
    out_prefix: str,
) -> dict[str, Any]:
    """Build ComfyUI workflow for <= 48 frames:
    VHS_LoadImagesPath -> ImageResizeKJv2 (1920x1080 lanczos) ->
    optional overlay (4A/5A) -> bottom-aligned subtitle bar + CreateTextMask -> SaveImage.
    """
    wf: dict[str, Any] = {
        "1": {
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": str(chunk_dir.resolve()),
                "image_load_cap": 0,
                "skip_first_images": 0,
                "select_every_nth": 1,
            },
        },
        "2": {
            "class_type": "ImageResizeKJv2",
            "inputs": {
                "image": ["1", 0],
                "width": TARGET_WIDTH,
                "height": TARGET_HEIGHT,
                "upscale_method": "lanczos",
                "keep_proportion": "stretch",
                "pad_color": "0, 0, 0",
                "crop_position": "center",
                "divisible_by": 2,
                "device": "cpu",
            },
        },
    }

    current_img = ["2", 0]
    nid = 10

    if overlay is not None:
        box_img_id = str(nid)
        box_mask_id = str(nid + 1)
        box_comp_id = str(nid + 2)
        txt_id = str(nid + 3)
        txt_comp_id = str(nid + 4)
        nid += 5

        wf[box_img_id] = {
            "class_type": "EmptyImage",
            "inputs": {
                "width": overlay.box_w,
                "height": overlay.box_h,
                "batch_size": 1,
                "color": 0,
            },
        }
        wf[box_mask_id] = {
            "class_type": "SolidMask",
            "inputs": {
                "value": overlay.box_opacity,
                "width": overlay.box_w,
                "height": overlay.box_h,
            },
        }
        wf[box_comp_id] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": current_img,
                "source": [box_img_id, 0],
                "x": overlay.box_x,
                "y": overlay.box_y,
                "resize_source": False,
                "mask": [box_mask_id, 0],
            },
        }
        wf[txt_id] = {
            "class_type": "CreateTextMask",
            "inputs": {
                "invert": False,
                "frames": 1,
                "text_x": 24,
                "text_y": 18,
                "font_size": overlay.font_size,
                "font_color": overlay.font_color,
                "text": overlay.text,
                "font": font_name,
                "width": overlay.box_w,
                "height": overlay.box_h,
                "start_rotation": 0,
                "end_rotation": 0,
            },
        }
        wf[txt_comp_id] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": [box_comp_id, 0],
                "source": [txt_id, 0],
                "x": overlay.box_x,
                "y": overlay.box_y,
                "resize_source": False,
                "mask": [txt_id, 1],
            },
        }
        current_img = [txt_comp_id, 0]

    if caption_text:
        sub_box_h = 132
        sub_box_y = TARGET_HEIGHT - sub_box_h - 24  # y=924..1056 inside 1080p safe area
        box_img_id = str(nid)
        box_mask_id = str(nid + 1)
        box_comp_id = str(nid + 2)
        txt_id = str(nid + 3)
        txt_comp_id = str(nid + 4)
        nid += 5

        wf[box_img_id] = {
            "class_type": "EmptyImage",
            "inputs": {
                "width": TARGET_WIDTH,
                "height": sub_box_h,
                "batch_size": 1,
                "color": 0,
            },
        }
        wf[box_mask_id] = {
            "class_type": "SolidMask",
            "inputs": {
                "value": 0.65,
                "width": TARGET_WIDTH,
                "height": sub_box_h,
            },
        }
        wf[box_comp_id] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": current_img,
                "source": [box_img_id, 0],
                "x": 0,
                "y": sub_box_y,
                "resize_source": False,
                "mask": [box_mask_id, 0],
            },
        }
        wf[txt_id] = {
            "class_type": "CreateTextMask",
            "inputs": {
                "invert": False,
                "frames": 1,
                "text_x": 90,
                "text_y": 20,
                "font_size": 38,
                "font_color": "white",
                "text": caption_text,
                "font": font_name,
                "width": TARGET_WIDTH,
                "height": sub_box_h,
                "start_rotation": 0,
                "end_rotation": 0,
            },
        }
        wf[txt_comp_id] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": [box_comp_id, 0],
                "source": [txt_id, 0],
                "x": 0,
                "y": sub_box_y,
                "resize_source": False,
                "mask": [txt_id, 1],
            },
        }
        current_img = [txt_comp_id, 0]

    wf["99"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": current_img,
            "filename_prefix": out_prefix,
        },
    }
    return wf


def process_resize_and_captions_chunked(
    client: ComfyClient,
    chunks: list[RenderChunk],
    *,
    font_name: str,
    final_frames_dir: Path,
    stage_root: Path,
) -> None:
    """Process all chunks (<= 48 frames each) and persist frame_0000.png..frame_1439.png."""
    if final_frames_dir.exists():
        shutil.rmtree(final_frames_dir)
    final_frames_dir.mkdir(parents=True, exist_ok=True)
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    for chunk in chunks:
        chunk_stage = stage_root / f"chunk_{chunk.chunk_index:03d}"
        chunk_stage.mkdir(parents=True, exist_ok=True)
        try:
            for local_i, src_png in enumerate(chunk.frame_paths):
                shutil.copy2(src_png, chunk_stage / f"in_{local_i:04d}.png")

            wf = build_chunk_resize_caption_workflow(
                chunk_stage,
                caption_text=chunk.caption_text,
                overlay=chunk.overlay,
                font_name=font_name,
                out_prefix=f"interpolated/final_chunk_{chunk.chunk_index:03d}/frame",
            )
            _, hist = client.run_workflow(
                wf,
                step_key=f"phase4:resize_caption:chunk_{chunk.chunk_index:03d}",
                timeout_s=300.0,
            )
            out_files = [
                f
                for f in client.extract_output_files(hist)
                if f["filename"].lower().endswith(".png")
            ]
            expected_n = chunk.global_end - chunk.global_start
            if len(out_files) != expected_n:
                raise RuntimeError(
                    f"Chunk {chunk.chunk_index} ({chunk.shot_id} [{chunk.global_start},{chunk.global_end})) "
                    f"expected {expected_n} PNGs, got {len(out_files)}"
                )
            for offset, file_info in enumerate(out_files):
                global_idx = chunk.global_start + offset
                client.save_output_file(file_info, final_frames_dir / f"frame_{global_idx:04d}.png")
        finally:
            if chunk_stage.exists():
                shutil.rmtree(chunk_stage)
            client.free_memory(unload_models=True, free_memory=True)

    if stage_root.exists():
        shutil.rmtree(stage_root)


def build_vhs_export_workflow(
    final_frames_dir: Path,
    audio_path: Path | None,
    *,
    frames_per_batch: int,
    filename_prefix: str,
    fps: int = TARGET_FPS,
) -> dict[str, Any]:
    """Build VideoHelperSuite streaming export workflow with VHS_BatchManager."""
    combine_inputs: dict[str, Any] = {
        "images": ["2", 0],
        "frame_rate": fps,
        "loop_count": 0,
        "filename_prefix": filename_prefix,
        "format": "video/h264-mp4",
        "pix_fmt": "yuv420p",
        "crf": 19,
        "save_metadata": True,
        "trim_to_audio": False,
        "pingpong": False,
        "save_output": True,
        "meta_batch": ["1", 0],
    }
    wf: dict[str, Any] = {
        "1": {
            "class_type": "VHS_BatchManager",
            "inputs": {
                "frames_per_batch": frames_per_batch,
            },
        },
        "2": {
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": str(final_frames_dir.resolve()),
                "image_load_cap": 0,
                "skip_first_images": 0,
                "select_every_nth": 1,
                "meta_batch": ["1", 0],
            },
        },
    }
    if audio_path is not None:
        wf["3"] = {
            "class_type": "VHS_LoadAudio",
            "inputs": {
                "audio_file": str(audio_path.resolve()),
                "seek_seconds": 0.0,
                "duration": 0.0,
            },
        }
        combine_inputs["audio"] = ["3", 0]

    wf["4"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": combine_inputs,
    }
    return wf


def _find_matching_vhs_history(
    client: ComfyClient,
    filename_prefix: str,
    step_key: str,
) -> tuple[str, dict[str, Any]] | None:
    """Scan /history for the completed VHS_BatchManager run matching filename_prefix."""
    resp = client.session.get(f"{client.base_url}/history", timeout=client.request_timeout_s)
    resp.raise_for_status()
    all_hist = resp.json()
    for pid, entry in all_hist.items():
        if not isinstance(entry, dict):
            continue
        prompt_tuple = entry.get("prompt")
        if isinstance(prompt_tuple, list) and len(prompt_tuple) >= 3 and isinstance(prompt_tuple[2], dict):
            wf_prompt = prompt_tuple[2]
            node4 = wf_prompt.get("4", {})
            if node4.get("inputs", {}).get("filename_prefix") != filename_prefix:
                continue
        else:
            continue

        err = client._parse_history_error(entry, wf_prompt, step_key)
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

        outputs = entry.get("outputs") or {}
        gifs = (outputs.get("4") or {}).get("gifs") or []
        if gifs:
            return pid, entry
    return None


def run_vhs_batched_export(
    client: ComfyClient,
    workflow: dict[str, Any],
    *,
    filename_prefix: str,
    step_key: str = "phase4:vhs_export",
    timeout_s: float = 900.0,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Submit a VHS_BatchManager workflow and wait across all automatic requeues."""
    try:
        import websocket  # type: ignore
    except ImportError:
        websocket = None

    client_id = str(uuid.uuid4())
    ws = None
    if websocket is not None:
        try:
            ws = websocket.create_connection(
                f"{client.ws_base_url}/ws?clientId={client_id}",
                timeout=2.0,
            )
        except Exception:
            ws = None

    try:
        queued = client.queue_prompt(workflow, client_id=client_id, step_key=step_key)
        initial_prompt_id = queued["prompt_id"]
        seen_pids = {initial_prompt_id}
        deadline = time.monotonic() + timeout_s
        last_poll = 0.0

        while time.monotonic() < deadline:
            if ws is not None:
                try:
                    raw = ws.recv()
                    if isinstance(raw, str):
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        data = msg.get("data") or {}
                        pid = data.get("prompt_id")
                        if pid:
                            seen_pids.add(str(pid))
                        if mtype == "execution_error":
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
                        if mtype == "executed" and pid:
                            out = data.get("output") or {}
                            gifs = out.get("gifs") or []
                            if gifs:
                                hist = client.get_history(str(pid))
                                if hist is not None:
                                    return str(pid), hist, gifs[-1]
                except Exception as exc:
                    if isinstance(exc, ComfyClientError):
                        raise
            else:
                time.sleep(0.5)

            now = time.monotonic()
            if now - last_poll >= 1.5:
                last_poll = now
                for pid in list(seen_pids):
                    hist = client.get_history(pid)
                    if hist is None:
                        continue
                    err = client._parse_history_error(hist, workflow, step_key)
                    if err is not None:
                        client._record_failure(err)
                        raise ComfyNodeExecutionError(err)
                    gifs = ((hist.get("outputs") or {}).get("4") or {}).get("gifs") or []
                    if gifs:
                        return pid, hist, gifs[-1]
                matched = _find_matching_vhs_history(client, filename_prefix, step_key)
                if matched is not None:
                    pid, hist = matched
                    gifs = ((hist.get("outputs") or {}).get("4") or {}).get("gifs") or []
                    return pid, hist, gifs[-1]

        raise TimeoutError(
            f"Timed out waiting for VHS_BatchManager export ({filename_prefix}) after {timeout_s}s"
        )
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def export_final_mp4(
    client: ComfyClient,
    *,
    final_frames_dir: Path,
    audio_info: dict[str, Any],
    output_mp4_path: Path,
    frames_per_batch: int = DEFAULT_VHS_BATCH_SIZE,
) -> tuple[str, dict[str, Any]]:
    """Stream 1440 final PNGs + audio through VHS_VideoCombine and move atomically to output_mp4_path."""
    pngs = sorted(p for p in final_frames_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0)
    if len(pngs) != TOTAL_FRAMES_FINAL:
        raise RuntimeError(
            f"Expected {TOTAL_FRAMES_FINAL} PNG frames in {final_frames_dir}, found {len(pngs)}"
        )

    prefix = f"weakest_soldier_{int(time.time())}"
    used_abs = audio_info.get("used_abs_path")
    audio_path = Path(used_abs) if used_abs else None
    wf = build_vhs_export_workflow(
        final_frames_dir=final_frames_dir,
        audio_path=audio_path,
        frames_per_batch=frames_per_batch,
        filename_prefix=prefix,
        fps=TARGET_FPS,
    )
    prompt_id, _, gif_item = run_vhs_batched_export(
        client,
        wf,
        filename_prefix=prefix,
        step_key="phase4:vhs_export",
        timeout_s=900.0,
    )
    if not str(gif_item.get("filename", "")).lower().endswith(".mp4"):
        raise RuntimeError(f"Expected .mp4 output from VHS_VideoCombine, got {gif_item}")

    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = output_mp4_path.with_name(output_mp4_path.name + ".tmp")

    fullpath = gif_item.get("fullpath")
    if fullpath and Path(fullpath).is_file():
        shutil.copy2(fullpath, tmp_mp4)
        tmp_mp4.replace(output_mp4_path)
    else:
        content = client.fetch_output_bytes(
            gif_item["filename"],
            subfolder=gif_item.get("subfolder", ""),
            folder_type=gif_item.get("type", "output"),
        )
        tmp_mp4.write_bytes(content)
        tmp_mp4.replace(output_mp4_path)

    client.free_memory(unload_models=True, free_memory=True)
    return prompt_id, gif_item


def probe_mp4_pyav(mp4_path: Path) -> dict[str, Any]:
    """Inspect final MP4 using PyAV to record verified specs in assembly_metadata.json."""
    with av.open(str(mp4_path)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        v = v_streams[0] if v_streams else None
        a = a_streams[0] if a_streams else None
        frame_count = 0
        if v is not None:
            if v.frames and v.frames > 0:
                frame_count = int(v.frames)
            else:
                for _ in container.demux(v):
                    frame_count += 1
        duration = (
            float(container.duration / av.time_base)
            if container.duration is not None
            else 0.0
        )
        avg_rate = v.average_rate if (v is not None and v.average_rate is not None) else Fraction(0, 1)
        audio_duration = (
            float(a.duration * a.time_base)
            if (a is not None and a.duration is not None and a.time_base is not None)
            else None
        )
        return {
            "format_name": container.format.name,
            "video_codec": v.codec_context.name if v is not None else None,
            "width": v.width if v is not None else 0,
            "height": v.height if v is not None else 0,
            "fps": float(avg_rate),
            "fps_fraction": f"{avg_rate.numerator}/{avg_rate.denominator}",
            "frame_count": frame_count,
            "duration_s": round(duration, 4),
            "has_audio": a is not None,
            "audio_codec": a.codec_context.name if a is not None else None,
            "audio_duration_s": round(audio_duration, 4) if audio_duration is not None else None,
            "size_bytes": mp4_path.stat().st_size,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 4: 3x VFI, last-frame repeat, 1080p Lanczos, KJNodes captions/overlays, VHS export."
    )
    parser.add_argument(
        "--vfi",
        choices=("auto", "rife", "film"),
        default="auto",
        help="VFI backend: auto (RIFE with FILM fallback), rife, or film.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Max frames per resize+caption ComfyUI chunk (1..{DEFAULT_CHUNK_SIZE}, default {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_VHS_BATCH_SIZE,
        help=f"VHS_BatchManager frames_per_batch for final MP4 export (default {DEFAULT_VHS_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--skip-vfi",
        action="store_true",
        help="Reuse existing output/interpolated/shots/<id>/frames/ (84/96 PNGs) and skip VFI.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Reuse existing 1440 PNGs in output/interpolated/final_frames/ and run VHS export only.",
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="Skip audio/voice.m4a validation and muxing (export video-only H.264 MP4).",
    )
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="Omit all bottom dialogue/narrator captions.",
    )
    parser.add_argument(
        "--no-overlays",
        action="store_true",
        help="Omit all shot-scoped screen overlays (4A/5A).",
    )
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Validate scenes.json timeline, caption/overlay intervals, and chunk plan without running ComfyUI.",
    )
    args = parser.parse_args(argv)

    scenes_path = PROJECT_DIR / "scenes.json"
    if not scenes_path.is_file():
        raise FileNotFoundError(f"Missing {scenes_path}; run Phase 3 build_scenes.py first")
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))

    timelines = build_shot_timelines(scenes["shots"], fps=TARGET_FPS)
    captions = [] if args.no_captions else build_caption_cues(fps=TARGET_FPS)
    overlays = [] if args.no_overlays else build_overlay_cues(timelines, fps=TARGET_FPS)

    if args.dry_run_plan:
        dummy_map = {
            tl.shot_id: [Path(f"frame_{i:04d}.png") for i in range(tl.target_frames_24fps)]
            for tl in timelines
        }
        chunks = plan_render_chunks(
            timelines, captions, overlays, dummy_map, chunk_size=args.chunk_size
        )
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "skip_audio": bool(args.skip_audio),
                    "total_shots": len(timelines),
                    "total_frames_24fps": sum(t.target_frames_24fps for t in timelines),
                    "total_captions": len(captions),
                    "total_overlays": len(overlays),
                    "total_chunks": len(chunks),
                    "max_chunk_frames": max(c.global_end - c.global_start for c in chunks),
                    "shots": [
                        {
                            "id": t.shot_id,
                            "frames_8fps": t.frames_8fps,
                            "frames_24fps": t.target_frames_24fps,
                            "global_range": [t.start_frame, t.end_frame],
                        }
                        for t in timelines
                    ],
                },
                indent=2,
            )
        )
        return 0

    interpolated_dir = PROJECT_DIR / "output" / "interpolated"
    interpolated_shots_dir = interpolated_dir / "shots"
    final_frames_dir = interpolated_dir / "final_frames"
    output_mp4_path = PROJECT_DIR / "output" / "weakest_soldier.mp4"
    interpolated_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preconditions: shots (unless --export-only) + optional audio/voice.m4a
    if not args.export_only:
        check_shot_preconditions(timelines, skip_vfi=args.skip_vfi)

    if args.skip_audio:
        audio_info: dict[str, Any] = {
            "audio_skipped": True,
            "audio_reason": "User confirmed no audio work required",
            "source_path": None,
            "used_path": None,
            "used_abs_path": None,
            "original_duration_s": None,
            "used_duration_s": None,
            "deviation_from_60s": None,
            "normalized_to_60s": False,
        }
    else:
        voice_path = PROJECT_DIR / "audio" / "voice.m4a"
        try:
            audio_info = prepare_audio_track(voice_path, interpolated_dir)
            audio_info["audio_skipped"] = False
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    # 2. ComfyUI health & /object_info verification
    client = ComfyClient()
    stats = ensure_comfyui_running(client)
    _, font_name = verify_required_nodes_and_font(client, skip_audio=args.skip_audio)
    print(
        f"ComfyUI ready: version={stats['system'].get('comfyui_version')} "
        f"device={stats['devices'][0].get('name')} font={font_name}"
    )

    t_start = time.monotonic()
    with PeakMemoryTracker(client) as mem_tracker:
        shot_vfi_records: list[dict[str, Any]] = []
        vfi_backend_selected = args.vfi
        vfi_fallback_reason: str | None = None
        chunks_count = 0

        if not args.export_only:
            if not args.skip_vfi:
                first_shot_dir = PROJECT_DIR / "output" / "shots" / timelines[0].shot_id / "frames"
                vfi_backend_selected, vfi_fallback_reason = select_vfi_backend(
                    client, first_shot_dir, interpolated_dir, args.vfi
                )
                print(f"Selected VFI backend: {vfi_backend_selected} (fallback={vfi_fallback_reason})")

            shot_frame_map: dict[str, list[Path]] = {}
            for tl in timelines:
                dest_dir = interpolated_shots_dir / tl.shot_id / "frames"
                if args.skip_vfi:
                    pngs = sorted(
                        p for p in dest_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0
                    )
                    if len(pngs) != tl.target_frames_24fps:
                        raise RuntimeError(
                            f"--skip-vfi set but {dest_dir} has {len(pngs)} PNGs (expected {tl.target_frames_24fps})"
                        )
                    shot_frame_map[tl.shot_id] = pngs
                    shot_vfi_records.append(
                        {
                            "shot_id": tl.shot_id,
                            "backend": "existing",
                            "frames_8fps": tl.frames_8fps,
                            "frames_24fps": len(pngs),
                            "global_range": [tl.start_frame, tl.end_frame],
                        }
                    )
                else:
                    print(
                        f"=== VFI {tl.shot_id} ({tl.frames_8fps} -> {tl.target_frames_24fps} frames, backend={vfi_backend_selected}) ==="
                    )
                    frames_24, used_backend, shot_fb = interpolate_and_repeat_shot(
                        client,
                        tl,
                        vfi_backend=vfi_backend_selected,
                        allow_auto_fallback=(args.vfi == "auto"),
                        interpolated_shots_dir=interpolated_shots_dir,
                    )
                    if shot_fb and not vfi_fallback_reason:
                        vfi_fallback_reason = shot_fb
                    if used_backend == "film" and args.vfi == "auto":
                        vfi_backend_selected = "film"
                    shot_frame_map[tl.shot_id] = frames_24
                    shot_vfi_records.append(
                        {
                            "shot_id": tl.shot_id,
                            "backend": used_backend,
                            "fallback_note": shot_fb,
                            "frames_8fps": tl.frames_8fps,
                            "frames_24fps": len(frames_24),
                            "global_range": [tl.start_frame, tl.end_frame],
                        }
                    )

            chunks = plan_render_chunks(
                timelines,
                captions,
                overlays,
                shot_frame_map,
                chunk_size=args.chunk_size,
            )
            chunks_count = len(chunks)
            print(
                f"=== Resize (1920x1080 lanczos) + Captions/Overlays across {chunks_count} chunks (<= {args.chunk_size} frames) ==="
            )
            process_resize_and_captions_chunked(
                client,
                chunks,
                font_name=font_name,
                final_frames_dir=final_frames_dir,
                stage_root=interpolated_dir / "_chunk_stage",
            )
        else:
            raw_interp_dir = PROJECT_DIR / "output" / "comfy_raw" / "interpolated"
            has_film = raw_interp_dir.is_dir() and any(raw_interp_dir.glob("*_film"))
            vfi_backend_selected = "film" if (args.vfi == "film" or has_film) else "rife"
            shot_frame_map = {}
            for tl in timelines:
                dest_dir = interpolated_shots_dir / tl.shot_id / "frames"
                pngs = (
                    sorted(p for p in dest_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0)
                    if dest_dir.is_dir()
                    else []
                )
                shot_frame_map[tl.shot_id] = pngs
                shot_vfi_records.append(
                    {
                        "shot_id": tl.shot_id,
                        "backend": vfi_backend_selected,
                        "frames_8fps": tl.frames_8fps,
                        "frames_24fps": len(pngs) if pngs else tl.target_frames_24fps,
                        "global_range": [tl.start_frame, tl.end_frame],
                    }
                )
            if all(len(shot_frame_map[tl.shot_id]) == tl.target_frames_24fps for tl in timelines):
                chunks_count = len(
                    plan_render_chunks(
                        timelines,
                        captions,
                        overlays,
                        shot_frame_map,
                        chunk_size=args.chunk_size,
                    )
                )

        print(
            f"=== VideoHelperSuite H.264 MP4 Export (1440 frames @ 24fps, batch={args.batch_size}) ==="
        )
        export_prompt_id, vhs_output_item = export_final_mp4(
            client,
            final_frames_dir=final_frames_dir,
            audio_info=audio_info,
            output_mp4_path=output_mp4_path,
            frames_per_batch=args.batch_size,
        )
        mem_summary = mem_tracker.summary()

    mp4_probe = probe_mp4_pyav(output_mp4_path)
    elapsed_s = round(time.monotonic() - t_start, 2)

    assembly_metadata = {
        "title": scenes.get("title", "Humanity's Weakest Soldier"),
        "vfi_requested": args.vfi,
        "vfi_backend": vfi_backend_selected.upper(),
        "vfi_checkpoint": "film_net_fp32.pt" if vfi_backend_selected == "film" else "rife49.pth",
        "vfi_fallback_reason": vfi_fallback_reason,
        "font_used": font_name,
        "chunk_size": args.chunk_size,
        "chunks_processed": chunks_count,
        "vhs_frames_per_batch": args.batch_size,
        "total_frames": TOTAL_FRAMES_FINAL,
        "fps": TARGET_FPS,
        "width": TARGET_WIDTH,
        "height": TARGET_HEIGHT,
        "duration_s": TOTAL_DURATION_S,
        "shots": shot_vfi_records,
        "captions": [
            {
                "index": c.index,
                "start_s": c.start_s,
                "end_s": c.end_s,
                "start_frame": c.start_frame,
                "end_frame": c.end_frame,
                "text": c.text,
            }
            for c in captions
        ],
        "overlays": [
            {
                "shot_id": o.shot_id,
                "start_s": o.start_s,
                "end_s": o.end_s,
                "start_frame": o.start_frame,
                "end_frame": o.end_frame,
                "text": o.text,
            }
            for o in overlays
        ],
        "audio_skipped": bool(args.skip_audio),
        "audio_reason": audio_info.get("audio_reason"),
        "audio": {k: v for k, v in audio_info.items() if k != "used_abs_path"},
        "vhs_export_prompt_id": export_prompt_id,
        "vhs_raw_output": vhs_output_item,
        "output_mp4": str(output_mp4_path.relative_to(PROJECT_DIR)),
        "final_mp4_probe": mp4_probe,
        "memory_summary": mem_summary,
        "elapsed_s": elapsed_s,
    }
    meta_path = interpolated_dir / "assembly_metadata.json"
    meta_path.write_text(json.dumps(assembly_metadata, indent=2) + "\n", encoding="utf-8")

    print(
        f"Phase 4 complete in {elapsed_s}s: {output_mp4_path} "
        f"({mp4_probe['width']}x{mp4_probe['height']}, {mp4_probe['fps_fraction']} fps, "
        f"{mp4_probe['frame_count']} frames, {mp4_probe['duration_s']}s, "
        f"audio={mp4_probe['audio_codec']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
