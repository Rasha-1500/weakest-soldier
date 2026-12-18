"""Black-box media output & artifact verification for shots, contact sheet, and weakest_soldier.mp4."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

import av
import imageio_ffmpeg
from PIL import Image

PROJECT_ROOT = Path(
    os.environ.get("WEAKEST_SOLDIER_ROOT", Path(__file__).resolve().parent.parent)
).resolve()

SHOT_IDS = [
    "1A", "1B", "2A", "2B",
    "3A", "3B", "4A", "4B",
    "5A", "5B", "6A", "6B",
    "7A", "7B", "8A", "8B",
]


def _inspect_with_ffprobe(mp4_path: Path) -> dict:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise FileNotFoundError("ffprobe not in PATH")
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-count_frames",
        "-of", "json",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = json.loads(proc.stdout)
    fmt = raw.get("format", {})
    streams = raw.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    v = v_streams[0] if v_streams else {}
    a = a_streams[0] if a_streams else {}

    fps_str = v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1"
    fps = float(Fraction(fps_str)) if "/" in fps_str else float(fps_str)
    nb_frames = int(v.get("nb_read_frames") or v.get("nb_frames") or 0)
    duration = float(fmt.get("duration") or v.get("duration") or 0.0)

    return {
        "backend": "ffprobe",
        "format_name": fmt.get("format_name", ""),
        "video_codec": v.get("codec_name"),
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "fps": fps,
        "fps_fraction": fps_str,
        "frame_count": nb_frames,
        "duration": duration,
        "has_audio": bool(a_streams),
        "audio_stream_count": len(a_streams),
        "audio_codec": a.get("codec_name") if a else None,
        "audio_duration": float(a.get("duration") or duration) if a else None,
    }


def _inspect_with_pyav(mp4_path: Path) -> dict:
    # Verify imageio_ffmpeg is available as part of the bundled media stack
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not ffmpeg_exe or not Path(ffmpeg_exe).is_file():
        raise RuntimeError(f"imageio_ffmpeg binary missing: {ffmpeg_exe}")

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

        duration = 0.0
        if container.duration is not None:
            duration = float(container.duration / av.time_base)
        elif v is not None and v.duration is not None and v.time_base is not None:
            duration = float(v.duration * v.time_base)

        avg_rate = v.average_rate if (v is not None and v.average_rate is not None) else Fraction(0, 1)
        audio_duration = None
        if a is not None and a.duration is not None and a.time_base is not None:
            audio_duration = float(a.duration * a.time_base)

        return {
            "backend": "pyav+imageio_ffmpeg",
            "format_name": container.format.name,
            "video_codec": v.codec_context.name if v is not None else None,
            "width": v.width if v is not None else 0,
            "height": v.height if v is not None else 0,
            "fps": float(avg_rate),
            "fps_fraction": f"{avg_rate.numerator}/{avg_rate.denominator}",
            "frame_count": frame_count,
            "duration": duration,
            "has_audio": a is not None,
            "audio_stream_count": len(a_streams),
            "audio_codec": a.codec_context.name if a is not None else None,
            "audio_duration": audio_duration,
        }


def inspect_mp4(mp4_path: Path) -> dict:
    if shutil.which("ffprobe"):
        return _inspect_with_ffprobe(mp4_path)
    return _inspect_with_pyav(mp4_path)


class TestMediaOutput(unittest.TestCase):
    def test_all_16_shots_and_metadata_exist(self) -> None:
        shots_dir = PROJECT_ROOT / "output" / "shots"
        self.assertTrue(shots_dir.is_dir(), f"Missing {shots_dir}")

        for shot_id in SHOT_IDS:
            shot_dir = shots_dir / shot_id
            with self.subTest(shot_id=shot_id):
                self.assertTrue(shot_dir.is_dir(), f"Missing shot directory {shot_dir}")

                meta_path = shot_dir / "metadata.json"
                self.assertTrue(meta_path.is_file(), f"Missing {meta_path}")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertIsInstance(meta, dict)
                self.assertIn("seed", meta)

                # Accept either rendered MP4 or PNG frames under output/shots/<id>/
                media_files = [
                    p
                    for p in shot_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".mp4", ".png"} and p.stat().st_size > 0
                ]
                self.assertTrue(
                    media_files,
                    f"No non-empty .mp4 or .png shot outputs found in {shot_dir}",
                )

    def test_contact_sheet_exists_and_valid(self) -> None:
        cs_path = PROJECT_ROOT / "output" / "contact_sheet.png"
        self.assertTrue(cs_path.is_file(), f"Missing {cs_path}")
        self.assertGreater(cs_path.stat().st_size, 0, f"Empty {cs_path}")
        with Image.open(cs_path) as img:
            img.verify()

    def test_final_mp4_specs(self) -> None:
        mp4_path = PROJECT_ROOT / "output" / "weakest_soldier.mp4"
        self.assertTrue(mp4_path.is_file(), f"Missing {mp4_path}")
        self.assertGreater(mp4_path.stat().st_size, 0, f"Empty {mp4_path}")

        info = inspect_mp4(mp4_path)
        self.assertIn("mp4", info["format_name"].lower(), f"Unexpected container: {info['format_name']}")
        self.assertEqual(info["video_codec"], "h264")
        self.assertEqual(info["width"], 1920)
        self.assertEqual(info["height"], 1080)
        self.assertAlmostEqual(info["fps"], 24.0, places=3)
        self.assertEqual(info["fps_fraction"], "24/1")
        self.assertEqual(info["frame_count"], 1440)
        self.assertAlmostEqual(info["duration"], 60.0, delta=0.15)

        assembly_meta_path = PROJECT_ROOT / "output" / "interpolated" / "assembly_metadata.json"
        audio_skipped = False
        assembly_meta = None
        if assembly_meta_path.is_file():
            assembly_meta = json.loads(assembly_meta_path.read_text(encoding="utf-8"))
            audio_skipped = assembly_meta.get("audio_skipped") is True

        if audio_skipped:
            audio_reason = (assembly_meta or {}).get("audio_reason")
            self.assertIsInstance(audio_reason, str)
            self.assertTrue(
                audio_reason.strip(),
                "assembly_metadata.json has audio_skipped=True but missing non-empty audio_reason",
            )
            self.assertEqual(
                info["audio_stream_count"],
                0,
                f"Expected 0 audio streams when audio_skipped=True, got {info['audio_stream_count']}",
            )
            self.assertFalse(info["has_audio"])
        else:
            self.assertTrue(info["has_audio"], "Final MP4 is missing an audio stream")
            self.assertEqual(info["audio_codec"], "aac")
            if info["audio_duration"] is not None:
                self.assertAlmostEqual(info["audio_duration"], 60.0, delta=0.25)

    def test_captions_and_overlays_metadata_if_present(self) -> None:
        interp_dir = PROJECT_ROOT / "output" / "interpolated"
        if not interp_dir.is_dir():
            return

        candidate_files = [
            interp_dir / "captions_metadata.json",
            interp_dir / "metadata.json",
            interp_dir / "assembly_metadata.json",
            PROJECT_ROOT / "output" / "captions_metadata.json",
        ]
        found_meta = None
        for path in candidate_files:
            if path.is_file():
                found_meta = json.loads(path.read_text(encoding="utf-8"))
                break

        if found_meta is not None:
            captions = found_meta.get("captions") or found_meta.get("caption_cues")
            if captions is not None:
                self.assertEqual(len(captions), 16, f"Expected 16 caption cues, got {len(captions)}")
            overlays = found_meta.get("overlays") or found_meta.get("screen_overlays")
            if overlays is not None:
                joined = json.dumps(overlays)
                self.assertIn("SEARCH: how to look busy in a war", joined)
                self.assertIn("BATTERY 2%", joined)

        final_frames_dir = interp_dir / "final_frames"
        if final_frames_dir.is_dir():
            pngs = sorted(final_frames_dir.glob("*.png"))
            if pngs:
                self.assertEqual(len(pngs), 1440, f"Expected 1440 final frames, got {len(pngs)}")


if __name__ == "__main__":
    unittest.main()
