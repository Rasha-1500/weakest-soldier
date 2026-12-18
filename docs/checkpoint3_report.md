# Checkpoint 3 Report — `scenes.json`, `render_shots.py` & Shot `1B` 16-Frame Pilot Benchmark

**Status**: Complete — **STOPPED at Checkpoint 3 (awaiting user approval before rendering all 16 shots)**  
**Project Directory**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier`  
**ComfyUI Server**: `http://127.0.0.1:8188` (`0.49.0`, Apple Silicon `mps`, `--lowvram`)

---

## 1. Selected Checkpoint 2 References & `scenes.json`

- **Selected Views** (recorded in `output/character_sheet/selected_refs.json`):
  1. `output/character_sheet/view_1_front.png` -> `input/dozer_ref_1.png` (`ComfyUI/input/dozer_ref_1.png`)
  2. `output/character_sheet/view_2_side.png` -> `input/dozer_ref_2.png` (`ComfyUI/input/dozer_ref_2.png`)
  3. `output/character_sheet/view_3_three_quarter.png` -> `input/dozer_ref_3.png` (`ComfyUI/input/dozer_ref_3.png`)
- **Canonical Specification**: Generated and validated `scenes.json` via `scripts/build_scenes.py`:
  - **16 shots** (`1A`..`8B`), **480** total 8 fps frames -> **1,440** total 24 fps frames (`60.0s`).
  - `has_dozer`: `false` ONLY on `1A` and `3A`; `true` on all other 14 shots.
  - `beta_schedule`: `"sqrt_linear (AnimateDiff)"` (verified from `docs/animatediff_lightning_workflow.json` and live `/object_info`).
  - Render settings: `768x432` (OOM fallback `640x360`), `8 fps`, context `16/4`, `4` steps, `euler`, `sgm_uniform`, CFG `1.5`, Motion LoRA `0.7`, IPAdapter `0.7`, OpenPose `0.8` (`end_percent=0.7`), FaceDetailer `16` steps / CFG `5.5` / `denoise=0.25`.

---

## 2. Checkpoint 3 Pilot Render (`1B`, 16 Frames)

Executed:
```bash
venv/bin/python scripts/render_shots.py --shot 1B --frames 16 --pilot
```

### 2.1 Measured Timing & Memory

| Metric | Measured Value |
|---|---|
| **Output Key / Path** | `output/shots/1B_pilot16/` (`frames/frame_0000.png`..`frame_0015.png`, `1B_pilot16.mp4`, `preview_grid.png`, `metadata.json`) |
| **Resolution** | `768x432` (`oom_fallback_used = false`) |
| **Frames / Seed** | `16` frames / seed `1002` |
| **Stage 1 (AnimateDiff-Lightning + IPAdapter Plus 3-ref)** | `123.56s` (`2m 03.6s`) |
| **Stage 2 (MediaPipe probe + KJNodes `CreateShapeMask` -> `MaskToSEGS` -> `DetailerForEach`)** | `87.61s` (`1m 27.6s`) |
| **Total Wall-Clock Time** | **`214.56s`** (`3m 34.6s`) |
| **Peak ComfyUI RSS Memory** | **`3,823.45 MB`** (`4,009,181,184` B) |
| **Minimum Free System RAM** | **`782.83 MB`** (`820,854,784` B) |
| **Post-`/free` ComfyUI RSS / Free RAM** | `2,132.95 MB` RSS / `4,816.99 MB` (`4.82 GB`) free RAM |
| **OOM Fallback Needed?** | **No** (`768x432` completed cleanly with `--lowvram` + stage-wise `POST /free`) |
| **Face-Fix Mode** | `kjnodes_mask` (`MediaPipe-FaceMeshPreprocessor` detected `0` stylized 2D cartoon face contours across 16 frames -> automatic KJNodes `CreateShapeMask` + `MaskToSEGS` + `DetailerForEach` fallback triggered) |

### 2.2 Visual Inspection (`1B_pilot16`)

Inspected `output/shots/1B_pilot16/preview_grid.png` and individual frames (`frame_0000.png`, `frame_0008.png`, `frame_0015.png`):
- **Strengths**: Clean 2D hand-drawn cel-shaded cartoon style, bold outlines, warm skin tones, olive uniform, messy black hair, and half-closed sleepy eyes consistent with the selected Dozer references. No artifacts, text, watermarks, or OOM degradation.
- **Observations for Checkpoint 3 Review**:
  1. **Temporal Motion**: Because `1B` has `camera_lora = "none"` and `IPAdapterAdvanced` (`weight=0.7`, `start_at=0.0..end_at=1.0`, `weight_type="linear"`), the 16 frames show subtle atmospheric drift but very low character motion (nearly still pose).
  2. **Helmet & Framing**: In this seed/composition, Dozer appears slightly right of center without his oversized helmet prominent, and MediaPipe detected `0` contours on the 2D cartoon face (triggering the upper-left KJNodes fallback mask `output/shots/1B_pilot16/fallback_mask.png`).
  3. If desired before Checkpoint 4, we can optionally supply `input/1B.mp4` pose guidance or tune IPAdapter scheduling (e.g., `end_at=0.8` or `ease out`) while keeping `ipadapter_weight=0.7` in `scenes.json`.

---

## 3. Full 16-Shot Render Time Estimate (480 Frames @ 8 fps)

Scaling from the `214.56s` (`16`-frame) pilot to all **16 shots** (`8 x 28` frames + `8 x 32` frames = `480` frames) with sliding context (`context_length=16`, `context_overlap=4`) and Motion LoRAs:

- **Stage 1 multiplier (`28/32` frames sliding context `16/4` + Motion LoRAs)**:
  - `28`-frame shots require **2** context windows (`~2.0x` Stage 1 UNet work vs 16-frame pilot ≈ `250s` each; `1A` without IPAdapter ≈ `200s`).
  - `32`-frame shots require **3** overlapping context windows (`~2.5x` Stage 1 UNet work ≈ `315s` each; `3A` without IPAdapter ≈ `260s`).
  - **Stage 1 Subtotal (16 shots)**: `~4,440s` (`~74 min`).
- **Stage 2 (`DetailerForEach`, 13 face shots = 392 frames @ ~5.48s/frame + probe)**:
  - `168` frames (`6 x 28`) + `224` frames (`7 x 32`) = `392` frames -> `~2,150s + ~60s` (`~37 min`).
- **`POST /free` & I/O overhead**: `~60s` (`~1 min`).
- **Estimated Total Full 16-Shot Wall-Clock Time**: **`~6,700s–7,550s` (~112–126 minutes / ~1.9–2.1 hours)** (`~2.0x–2.2x` per-shot multiplier over `16 x 214.56s = 3,433s`).

---

## 4. Preview Paths & Next Step

- **Pilot Preview Grid**: `output/shots/1B_pilot16/preview_grid.png`
- **Pilot Video (8 fps)**: `output/shots/1B_pilot16/1B_pilot16.mp4`
- **Sample Frames**:
  - `output/shots/1B_pilot16/frames/frame_0000.png`
  - `output/shots/1B_pilot16/frames/frame_0008.png`
  - `output/shots/1B_pilot16/frames/frame_0015.png`
- **Metadata**: `output/shots/1B_pilot16/metadata.json`

**Awaiting user approval at Checkpoint 3** to proceed with rendering all 16 shots sequentially (`scripts/render_shots.py --all`) and building `output/contact_sheet.png` for Checkpoint 4.
