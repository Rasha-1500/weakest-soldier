"""Black-box schema and asset tests for scenes.json, download_manifest.json, and character references."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(
    os.environ.get("WEAKEST_SOLDIER_ROOT", Path(__file__).resolve().parent.parent)
).resolve()

EXPECTED_DOZER = (
    "Private Dozer, thin young soldier, half-closed sleepy eyes, "
    "messy black hair, oversized helmet tilted back, wrinkled olive uniform, cracked phone"
)
EXPECTED_STYLE = (
    "2D hand-drawn cartoon, clean bold outlines, flat cel shading, "
    "painted background, warm skin tones, cold steel enemies"
)
EXPECTED_NEGATIVE = (
    "text, watermark, logo, extra fingers, extra limbs, "
    "deformed face, blurry, gore, 3D render, photorealistic, photograph"
)

EXPECTED_SHOTS = [
    (
        "1A",
        28,
        "PanLeft",
        False,
        1001,
        "desert plain at dawn, thousands of soldiers in perfect rows, gold dust, long shadows, wide shot",
        "extreme wide, high",
    ),
    (
        "1B",
        28,
        "none",
        True,
        1002,
        "DOZER asleep on his backpack behind the last row, rolls over lazily, medium shot",
        "medium, eye level",
    ),
    (
        "2A",
        28,
        "none",
        True,
        1003,
        "muddy trench in heavy rain, soldiers digging, a sergeant throws a shovel to DOZER",
        "wide, eye level",
    ),
    (
        "2B",
        28,
        "ZoomIn",
        True,
        1004,
        "DOZER lying under an umbrella, feet resting on the shovel, warm lantern, high angle",
        "medium, high",
    ),
    (
        "3A",
        32,
        "PanRight",
        False,
        1005,
        "soldiers hacking through dense jungle, sweating, green light shafts, side view",
        "wide side view",
    ),
    (
        "3B",
        32,
        "none",
        True,
        1006,
        "DOZER riding a supply cart, eating a banana, fanning himself with a leaf",
        "medium side view, slightly low",
    ),
    (
        "4A",
        32,
        "ZoomIn",
        True,
        1007,
        "snowy camp at night, soldiers sharpening blades by a fire, DOZER far behind in a sleeping bag using his phone",
        "wide, eye level",
    ),
    (
        "4B",
        32,
        "none",
        True,
        1008,
        "close-up of DOZER holding a map upside down, nodding seriously, an officer walks past, blue screen glow",
        "close-up, eye level",
    ),
    (
        "5A",
        28,
        "none",
        True,
        1009,
        "close-up of DOZER horrified, staring at his phone, orange firelight",
        "extreme close-up",
    ),
    (
        "5B",
        28,
        "ZoomOut",
        True,
        1010,
        "ruined city, giant war machines, soldiers charging, DOZER turning his back and walking away",
        "wide, low",
    ),
    (
        "6A",
        28,
        "none",
        True,
        1011,
        "DOZER shuffling through a scrapyard in slippers, testing broken sockets, purple night",
        "full body, eye level",
    ),
    (
        "6B",
        28,
        "TiltUp",
        True,
        1012,
        "low angle, DOZER beside a thick cable looking up at a huge glowing generator, red warning lights",
        "wide, very low",
    ),
    (
        "7A",
        32,
        "none",
        True,
        1013,
        "DOZER straining to pull an enormous electric plug, close-up of hands",
        "close-up of hands",
    ),
    (
        "7B",
        32,
        "ZoomIn",
        True,
        1014,
        "DOZER smiling as his phone charges, war machines behind him powering down into darkness",
        "medium, eye level",
    ),
    (
        "8A",
        32,
        "none",
        True,
        1015,
        "cliff at sunset, army cheering, a general pinning a medal on DOZER at the front",
        "medium close-up, low",
    ),
    (
        "8B",
        32,
        "ZoomOut",
        True,
        1016,
        "DOZER lying down while the whole army turns around, leaving him at the back, wide shot",
        "extreme wide, high",
    ),
]

ALLOWED_CAMERA_LORAS = {"PanLeft", "PanRight", "TiltUp", "ZoomIn", "ZoomOut", "none"}
DOWNLOAD_BUDGET_BYTES = 20_000_000_000


class TestScenesAndManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenes_path = PROJECT_ROOT / "scenes.json"
        cls.manifest_path = PROJECT_ROOT / "output" / "download_manifest.json"

    def test_scenes_json_exists_and_valid_constants(self) -> None:
        self.assertTrue(self.scenes_path.is_file(), f"Missing {self.scenes_path}")
        data = json.loads(self.scenes_path.read_text(encoding="utf-8"))

        constants = data.get("constants", {})
        self.assertEqual(constants.get("DOZER"), EXPECTED_DOZER)
        self.assertEqual(constants.get("STYLE"), EXPECTED_STYLE)
        self.assertEqual(constants.get("NEGATIVE"), EXPECTED_NEGATIVE)

    def test_render_settings(self) -> None:
        self.assertTrue(self.scenes_path.is_file(), f"Missing {self.scenes_path}")
        data = json.loads(self.scenes_path.read_text(encoding="utf-8"))
        rs = data.get("render_settings", {})

        res = (rs.get("width"), rs.get("height"))
        self.assertIn(
            res,
            {(768, 432), (640, 360)},
            f"Unexpected render resolution {res}; expected (768, 432) or OOM fallback (640, 360)",
        )
        self.assertEqual(rs.get("fps"), 8)
        self.assertEqual(rs.get("context_length"), 16)
        self.assertEqual(rs.get("context_overlap"), 4)
        self.assertEqual(rs.get("steps"), 4)
        self.assertEqual(rs.get("sampler_name"), "euler")
        self.assertEqual(rs.get("scheduler"), "sgm_uniform")
        self.assertAlmostEqual(float(rs.get("cfg")), 1.5, places=5)
        self.assertAlmostEqual(float(rs.get("motion_lora_strength")), 0.7, places=5)
        self.assertAlmostEqual(float(rs.get("ipadapter_weight")), 0.7, places=5)
        self.assertAlmostEqual(float(rs.get("openpose_strength")), 0.8, places=5)
        self.assertAlmostEqual(float(rs.get("openpose_end_percent")), 0.7, places=5)
        self.assertEqual(rs.get("beta_schedule"), "sqrt_linear (AnimateDiff)")

        self.assertEqual(rs.get("target_fps"), 24)
        self.assertEqual(rs.get("target_width"), 1920)
        self.assertEqual(rs.get("target_height"), 1080)
        self.assertEqual(rs.get("total_frames_final"), 1440)
        self.assertAlmostEqual(float(rs.get("total_duration_seconds")), 60.0, places=3)

    def test_16_shots_exact_spec(self) -> None:
        self.assertTrue(self.scenes_path.is_file(), f"Missing {self.scenes_path}")
        data = json.loads(self.scenes_path.read_text(encoding="utf-8"))
        shots = data.get("shots", [])
        self.assertEqual(len(shots), 16, f"Expected 16 shots, got {len(shots)}")

        total_8fps = 0
        total_24fps = 0
        for idx, (shot, expected) in enumerate(zip(shots, EXPECTED_SHOTS), start=1):
            exp_id, exp_frames, exp_lora, exp_has_dozer, exp_seed, exp_text, exp_cam = expected
            with self.subTest(shot_id=exp_id):
                self.assertEqual(shot.get("shot_number"), idx)
                self.assertEqual(shot.get("id"), exp_id)
                self.assertEqual(shot.get("frames"), exp_frames)
                self.assertIn(shot.get("frames"), (28, 32))
                self.assertEqual(shot.get("target_frames_24fps"), exp_frames * 3)

                lora = shot.get("camera_lora")
                self.assertIn(lora, ALLOWED_CAMERA_LORAS)
                self.assertEqual(lora, exp_lora)
                if lora == "none":
                    self.assertIn(shot.get("motion_lora_file"), (None, ""))
                else:
                    self.assertEqual(shot.get("motion_lora_file"), f"v2_lora_{lora}.ckpt")

                self.assertIs(shot.get("has_dozer"), exp_has_dozer)
                self.assertEqual(shot.get("seed"), exp_seed)
                self.assertEqual(shot.get("shot_text"), exp_text)
                self.assertEqual(shot.get("camera"), exp_cam)
                self.assertEqual(shot.get("negative_prompt"), EXPECTED_NEGATIVE)

                prompt = shot.get("prompt", "")
                self.assertIn(EXPECTED_STYLE, prompt)
                self.assertIn(exp_cam, prompt)
                expanded_text = exp_text.replace("DOZER", EXPECTED_DOZER)
                self.assertIn(expanded_text, prompt)
                self.assertNotIn("DOZER", prompt)

                total_8fps += shot["frames"]
                total_24fps += shot["target_frames_24fps"]

        self.assertEqual(total_8fps, 480)
        self.assertEqual(total_24fps, 1440)

    def test_download_manifest_budget(self) -> None:
        self.assertTrue(self.manifest_path.is_file(), f"Missing {self.manifest_path}")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        summary = manifest.get("summary_bytes", {})
        total_bytes = summary.get("total_bytes")
        self.assertIsInstance(total_bytes, int)
        self.assertGreater(total_bytes, 0)

        waiver = bool(manifest.get("user_waiver") or manifest.get("waiver_approved"))
        if not waiver:
            self.assertLessEqual(
                total_bytes,
                DOWNLOAD_BUDGET_BYTES,
                f"Download total {total_bytes} exceeds 20 GB cap {DOWNLOAD_BUDGET_BYTES}",
            )
            self.assertTrue(manifest.get("within_budget", False))

    def test_character_sheet_and_selected_refs(self) -> None:
        cs_dir = PROJECT_ROOT / "output" / "character_sheet"
        expected_cs_files = [
            "view_1_front.png",
            "view_2_side.png",
            "view_3_three_quarter.png",
            "view_4_face_closeup.png",
            "character_sheet_grid.png",
        ]
        for fname in expected_cs_files:
            fpath = cs_dir / fname
            with self.subTest(character_sheet_file=fname):
                self.assertTrue(fpath.is_file(), f"Missing {fpath}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty {fpath}")
                with Image.open(fpath) as img:
                    img.verify()

        for i in (1, 2, 3):
            ref_path = PROJECT_ROOT / "input" / f"dozer_ref_{i}.png"
            with self.subTest(dozer_ref=ref_path.name):
                self.assertTrue(ref_path.is_file(), f"Missing {ref_path}")
                self.assertGreater(ref_path.stat().st_size, 0, f"Empty {ref_path}")
                with Image.open(ref_path) as img:
                    img.verify()


if __name__ == "__main__":
    unittest.main()
