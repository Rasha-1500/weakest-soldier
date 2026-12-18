"""Black-box audit of ComfyUI custom_nodes (9-pack cap) and live ComfyUI MPS/node health."""

from __future__ import annotations

import json
import os
import unittest
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("WEAKEST_SOLDIER_ROOT", Path(__file__).resolve().parent.parent)
).resolve()
COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")

ALLOWED_NODE_PACKS = {
    "ComfyUI-Manager",
    "comfyui_controlnet_aux",
    "ComfyUI-AnimateDiff-Evolved",
    "ComfyUI-VideoHelperSuite",
    "ComfyUI-Advanced-ControlNet",
    "ComfyUI-Impact-Pack",
    "ComfyUI-Frame-Interpolation",
    "ComfyUI-KJNodes",
    "ComfyUI_IPAdapter_plus",
}

REQUIRED_NODES_BY_PACK = {
    "ComfyUI-AnimateDiff-Evolved": [
        "ADE_AnimateDiffLoaderGen1",
        "ADE_AnimateDiffLoRALoader",
        "ADE_AnimateDiffUniformContextOptions",
        "ADE_UseEvolvedSampling",
    ],
    "ComfyUI_IPAdapter_plus": [
        "IPAdapterAdvanced",
        "IPAdapterUnifiedLoader",
        "IPAdapterModelLoader",
        "CLIPVisionLoader",
    ],
    "ComfyUI-Advanced-ControlNet": [
        "ACN_AdvancedControlNetApply",
        "ACN_ControlNetLoaderAdvanced",
    ],
    "comfyui_controlnet_aux": [
        "DWPreprocessor",
        "OpenposePreprocessor",
        "DepthAnythingPreprocessor",
        "MediaPipe-FaceMeshPreprocessor",
    ],
    "ComfyUI-Impact-Pack": [
        "FaceDetailer",
        "MaskToSEGS",
        "DetailerForEach",
        "MediaPipeFaceMeshToSEGS",
    ],
    "ComfyUI-Frame-Interpolation": [
        "RIFE VFI",
        "FILM VFI",
    ],
    "ComfyUI-KJNodes": [
        "ImageResizeKJv2",
        "CreateTextMask",
        "CreateShapeMask",
        "ImageCompositeMasked",
    ],
    "ComfyUI-VideoHelperSuite": [
        "VHS_VideoCombine",
        "VHS_LoadAudio",
        "VHS_LoadVideo",
        "VHS_BatchManager",
        "VHS_LoadImagesPath",
    ],
}


def _fetch_json(path: str, timeout: float = 10.0) -> dict:
    url = f"{COMFY_URL}{path}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise AssertionError(f"GET {url} returned HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


class TestComfyHealth(unittest.TestCase):
    def test_custom_nodes_exact_9_packs(self) -> None:
        custom_nodes_dir = PROJECT_ROOT / "ComfyUI" / "custom_nodes"
        self.assertTrue(custom_nodes_dir.is_dir(), f"Missing {custom_nodes_dir}")

        found_dirs = {
            p.name
            for p in custom_nodes_dir.iterdir()
            if p.is_dir() and p.name != "__pycache__"
        }
        extra = sorted(found_dirs - ALLOWED_NODE_PACKS)
        missing = sorted(ALLOWED_NODE_PACKS - found_dirs)
        self.assertFalse(extra, f"Unauthorized node pack directory/directories found: {extra}")
        self.assertFalse(missing, f"Missing required node pack directory/directories: {missing}")
        self.assertEqual(found_dirs, ALLOWED_NODE_PACKS)

    def test_live_system_stats_mps_and_manager(self) -> None:
        try:
            stats = _fetch_json("/system_stats")
        except (urllib.error.URLError, TimeoutError) as exc:
            self.fail(f"Live ComfyUI server unreachable at {COMFY_URL}/system_stats: {exc}")

        devices = stats.get("devices", [])
        self.assertTrue(devices, "No devices reported by /system_stats")
        mps_devices = [d for d in devices if d.get("type") == "mps"]
        self.assertTrue(
            mps_devices,
            f"Expected Apple Silicon MPS device in /system_stats, got {devices}",
        )

        system = stats.get("system", {})
        argv = system.get("argv", [])
        self.assertIn(
            "--enable-manager",
            argv,
            f"Expected --enable-manager in ComfyUI launch argv, got {argv}",
        )

    def test_live_object_info_required_nodes(self) -> None:
        try:
            object_info = _fetch_json("/object_info", timeout=15.0)
        except (urllib.error.URLError, TimeoutError) as exc:
            self.fail(f"Live ComfyUI server unreachable at {COMFY_URL}/object_info: {exc}")

        self.assertGreater(len(object_info), 100, "Suspiciously small /object_info registry")

        missing_nodes: list[str] = []
        for pack_name, node_names in REQUIRED_NODES_BY_PACK.items():
            for node_name in node_names:
                if node_name not in object_info:
                    missing_nodes.append(f"{pack_name}:{node_name}")

        self.assertFalse(
            missing_nodes,
            f"Missing required ComfyUI nodes in /object_info: {missing_nodes}",
        )

        # Verify official AnimateDiff-Lightning beta_schedule option is supported
        ad_loader = object_info["ADE_AnimateDiffLoaderGen1"]
        beta_spec = ad_loader.get("input", {}).get("required", {}).get("beta_schedule", [])
        options = []
        if len(beta_spec) >= 2 and isinstance(beta_spec[1], dict):
            options = beta_spec[1].get("options", [])
        elif beta_spec and isinstance(beta_spec[0], list):
            options = beta_spec[0]
        self.assertIn(
            "sqrt_linear (AnimateDiff)",
            options,
            f"'sqrt_linear (AnimateDiff)' not in ADE_AnimateDiffLoaderGen1 beta_schedule options: {options}",
        )


if __name__ == "__main__":
    unittest.main()
