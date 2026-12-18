# Checkpoint 1 Report — Environment, 9 Node Packs & Official Models

**Status**: Complete (awaiting user approval before Phase 2)  
**Project Directory**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier`  
**ComfyUI Server**: Running cleanly on `http://127.0.0.1:8188` (`--enable-manager --lowvram`)

---

## 1. System & Runtime Environment

| Component | Observed Value |
|---|---|
| **OS** | macOS `26.6` (`BuildVersion: 25G72`) |
| **Chip** | `Apple M5` (`arm64`) |
| **Memory (Unified RAM)** | `17,179,869,184` B (`16 GB`) |
| **Free Disk on `/`** | `397,500,836` KiB (~`379 GiB` free / `460 GiB` total) |
| **Python (`venv/`)** | `3.11.18` (from `~/.local/bin/python3.11 -m venv`) |
| **PyTorch** | `2.15.0` (`torch.backends.mps.is_built() == True`, `torch.backends.mps.is_available() == True`) |
| **ComfyUI** | `0.49.0` (commit `d01a94788a03b30ee1772a764e438686dcdc0408`) |
| **`manager_requirements.txt`** | Installed (`comfyui_manager==4.6`, `--no-cache-dir`) |
| **Media & API Libraries** | `av==18.1.1`, `imageio-ffmpeg==0.8.2`, `Pillow==13.0.0`, `requests==2.34.2`, `websocket-client==1.9.2` |
| **`imageio-ffmpeg` Binary** | `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier/venv/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0` |

---

## 2. Installed Custom Node Packs (Exact 9 Allowed Packs)

All 9 packs loaded cleanly at ComfyUI startup with **0 import errors** (`1983` total nodes registered in `/object_info`):

| # | Directory (`ComfyUI/custom_nodes/`) | Git Commit | Size (Bytes, excl. `ckpts/`) | Notes |
|---|---|---|---|---|
| 1 | `ComfyUI-Manager` | `81233820` | `228,155,862` | Installed with `ComfyUI/manager_requirements.txt` (`--enable-manager`) |
| 2 | `comfyui_controlnet_aux` | `c2655d2` | `94,265,699` | Pre-downloaded `face_landmarker.task` under `ckpts/mediapipe/` |
| 3 | `ComfyUI-AnimateDiff-Evolved` | `9257651` | `69,768,120` | Core AnimateDiff + Motion LoRA + Context nodes |
| 4 | `ComfyUI-VideoHelperSuite` | `775ae69` | `1,415,910` | Uses `VHS_FORCE_FFMPEG_PATH` (`imageio-ffmpeg`) |
| 5 | `ComfyUI-Advanced-ControlNet` | `27a67fe` | `1,308,473` | Timestep/percentage scheduling |
| 6 | `ComfyUI-Impact-Pack` | `cefd6ec1` | `194,381,212` | `mediapipe==1.4.0` installed cleanly on arm64/Py3.11 (note below) |
| 7 | `ComfyUI-Frame-Interpolation` | `1dc610d` | `101,496,353` | Installed via `requirements-no-cupy.txt` (**skipped `cupy`**) |
| 8 | `ComfyUI-KJNodes` | `01cec8f` | `30,931,184` | Bundled fonts under `fonts/` + resize/mask/text nodes |
| 9 | `ComfyUI_IPAdapter_plus` | `a0f451a` | `5,751,578` | `IPAdapterAdvanced` + `IPAdapterUnifiedLoader` |
| **Subtotal** | | | **`727,491,087`** (`0.7275 GB`) | |

---

## 3. Downloaded Official Models & Checkpoints

All downloads passed pre-download `Content-Length` budget verification (`<= 20,000,000,000 B`) and SHA-256 verification (recorded in `output/download_manifest.json`):

| Asset | Local Path | Bytes | SHA-256 (prefix) |
|---|---|---|---|
| `toonyou_beta6.safetensors` | `ComfyUI/models/checkpoints/toonyou_beta6.safetensors` | `2,299,933,946` | `e8d456c42e12` |
| `animatediff_lightning_4step_comfyui.safetensors` | `ComfyUI/models/animatediff_models/animatediff_lightning_4step_comfyui.safetensors` | `908,929,664` | `aeb66ae8ff4a` |
| `animatediff_lightning_workflow.json` | `docs/animatediff_lightning_workflow.json` | `9,510` | `5f9d1d7f9862` |
| `v2_lora_PanLeft.ckpt` | `ComfyUI/models/animatediff_motion_lora/v2_lora_PanLeft.ckpt` | `77,474,499` | `ed79025f8bea` |
| `v2_lora_PanRight.ckpt` | `ComfyUI/models/animatediff_motion_lora/v2_lora_PanRight.ckpt` | `77,474,499` | `f4eb9154623c` |
| `v2_lora_TiltUp.ckpt` | `ComfyUI/models/animatediff_motion_lora/v2_lora_TiltUp.ckpt` | `77,474,499` | `c0ee2f181fc6` |
| `v2_lora_ZoomIn.ckpt` | `ComfyUI/models/animatediff_motion_lora/v2_lora_ZoomIn.ckpt` | `77,474,499` | `70ce8b9057b1` |
| `v2_lora_ZoomOut.ckpt` | `ComfyUI/models/animatediff_motion_lora/v2_lora_ZoomOut.ckpt` | `77,474,499` | `4172fb2d3641` |
| `control_v11p_sd15_openpose.pth` | `ComfyUI/models/controlnet/control_v11p_sd15_openpose.pth` | `1,445,235,707` | `db97becd92cd` |
| `control_v11f1p_sd15_depth.pth` | `ComfyUI/models/controlnet/control_v11f1p_sd15_depth.pth` | `1,445,235,365` | `761077ffe369` |
| `ip-adapter-plus_sd15.safetensors` | `ComfyUI/models/ipadapter/ip-adapter-plus_sd15.safetensors` | `98,183,288` | `a1c250be4045` |
| `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | `ComfyUI/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | `2,528,373,448` | `6ca9667da1ca` |
| `rife49.pth` | `ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/rife49.pth` | `21,345,274` | `e55fd00f3cc1` |
| `film_net_fp32.pt` | `ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/film/film_net_fp32.pt` | `137,905,674` | `10aadc0d25ad` |
| `face_landmarker.task` | `ComfyUI/custom_nodes/comfyui_controlnet_aux/ckpts/mediapipe/face_landmarker.task` | `3,758,596` | `64184e229b26` |

---

## 4. Cumulative Disk Budget vs. 20 GB Limit

| Category | Measured Bytes | GB (Base-10) |
|---|---:|---:|
| `venv/` (`--no-cache-dir`) | `2,664,869,520` | `2.6649 GB` |
| `ComfyUI/` core (excl. `models/` & `custom_nodes/`) | `161,663,591` | `0.1617 GB` |
| `ComfyUI/custom_nodes/` (9 node packs, excl. `ckpts/`) | `727,491,087` | `0.7275 GB` |
| `ComfyUI/models/` | `9,113,299,448` | `9.1133 GB` |
| `ckpts/` (`RIFE`, `FILM`, `mediapipe/face_landmarker.task`) | `163,009,544` | `0.1630 GB` |
| `docs/animatediff_lightning_workflow.json` | `9,510` | `0.0000 GB` |
| **Total Cumulative** | **`12,830,342,700`** | **`12.8303 GB`** |
| **Budget Limit** | **`20,000,000,000`** | **`20.0000 GB`** |
| **Remaining Headroom** | **`7,169,657,300`** | **`7.1697 GB`** |

---

## 5. Live `/system_stats`, `/object_info`, `beta_schedule`, Fonts & Smoke Tests

### 5.1 `beta_schedule` Verified from Official Lightning Workflow & `/object_info`
- `docs/animatediff_lightning_workflow.json` (`ADE_AnimateDiffLoaderGen1`, node `10`):
  - `model_name`: `"animatediff_lightning_4step_comfyui.safetensors"`
  - `beta_schedule`: **`"sqrt_linear (AnimateDiff)"`**
- Verified present in live `/object_info["ADE_AnimateDiffLoaderGen1"]["input"]["required"]["beta_schedule"]` options.

### 5.2 Exact Installed Node Names (`/object_info`)
- **AnimateDiff**: `ADE_AnimateDiffLoaderGen1`, `ADE_AnimateDiffLoRALoader`, `ADE_AnimateDiffUniformContextOptions`, `ADE_AnimateDiffSamplingSettings`
- **IPAdapter**: `IPAdapterAdvanced`, `IPAdapterUnifiedLoader`, `IPAdapterModelLoader`, `CLIPVisionLoader`
- **Advanced ControlNet**: `ACN_AdvancedControlNetApply`, `ACN_ControlNetLoaderAdvanced`
- **ControlNet Aux**: `DWPreprocessor`, `OpenposePreprocessor`, `DepthAnythingPreprocessor`, `DepthAnythingV2Preprocessor`, `MiDaS-DepthMapPreprocessor`, `MediaPipe-FaceMeshPreprocessor`
- **Impact Pack & MediaPipe Compatibility Note**:
  - `FaceDetailer`, `DetailerForEach`, `MaskToSEGS`, `MediaPipeFaceMeshToSEGS` are all registered and active.
  - Note for Phase 3/5: `ComfyUI-Impact-Pack` provides `MediaPipeFaceMeshToSEGS` (not `MediaPipeFaceMeshDetectorProvider`; `UltralyticsDetectorProvider` is in a separate unrequested pack). With the 9 allowed packs, `MediaPipe-FaceMeshPreprocessor` (`comfyui_controlnet_aux`, using `mediapipe==1.4.0` Tasks API + `face_landmarker.task`) -> `MediaPipeFaceMeshToSEGS` -> `DetailerForEach` provides MediaPipe face detailing without adding any 10th node pack, with KJNodes `CreateShapeMask` -> `MaskToSEGS` -> `DetailerForEach` as the 0-SEGS fallback.
- **Frame Interpolation**: `RIFE VFI` (`rife49.pth`), `FILM VFI` (`film_net_fp32.pt`)
- **KJNodes**: `ImageResizeKJv2` (supports `lanczos` and `lanczos_antiring`), `CreateTextMask`, `CreateShapeMask`, `ImageCompositeMasked`
- **VideoHelperSuite**: `VHS_VideoCombine`, `VHS_LoadAudio`, `VHS_LoadVideo`, `VHS_BatchManager`, `VHS_LoadImagesPath`

### 5.3 Verified Font Paths
- **KJNodes `CreateTextMask` built-in options**: `['FreeMono.ttf', 'FreeMonoBoldOblique.otf', 'TTNorms-Black.otf']` (stored in `ComfyUI/custom_nodes/ComfyUI-KJNodes/fonts/`).
- **macOS System `.ttf` fonts**: `/System/Library/Fonts/Supplemental/Arial.ttf`, `/System/Library/Fonts/Supplemental/Arial Bold.ttf`, `/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf`, etc.

### 5.4 Phase 1 Functional Smoke Test (MPS)
Executed a live ComfyUI workflow (`POST /prompt`) on `127.0.0.1:8188` (`mps` device):
- `RIFE VFI` (`rife49.pth`, 2 frames, `multiplier=3`): **PASSED** (returned 4 frames)
- `FILM VFI` (`film_net_fp32.pt`, 2 frames, `multiplier=3`): **PASSED** (returned 4 frames)
- `VHS_LoadAudio` (1.0s AAC `.m4a` via `VHS_FORCE_FFMPEG_PATH`) + `VHS_VideoCombine` (`video/h264-mp4`, `24 fps`): **PASSED** (produced valid H.264 MP4 with audio stream)
- `CreateTextMask` (`FreeMono.ttf`): **PASSED**
- `POST /free` (`{"unload_models": true, "free_memory": true}`): **PASSED**
