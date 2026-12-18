# Checkpoint 5 Report — Final Assembly, 1080p Captions & H.264 MP4 Export

**Status**: Complete  
**Project Directory**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier`  
**Final Deliverable**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier/output/weakest_soldier.mp4`  
**Assembly Metadata**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier/output/interpolated/assembly_metadata.json`

---

## 1. Final Output Media Verification (`PyAV` / `VHS_VideoCombine`)

| Metric | Observed Value |
|---|---|
| **Output Path** | `output/weakest_soldier.mp4` |
| **File Size** | `68,322,035` bytes (`65.16 MiB` / `68.32 MB`) |
| **Container** | MP4 (`mov,mp4,m4a,3gp,3g2,mj2`) |
| **Video Codec / Pixel Format** | `h264` / `yuv420p` (`crf=19`) |
| **Resolution** | `1920x1080` (upscaled via KJNodes `ImageResizeKJv2`, `lanczos`) |
| **Frame Rate** | `24 fps` (`24/1`) |
| **Frame Count** | `1,440` (`8 x 84` + `8 x 96`) |
| **Duration** | `60.0s` |
| **Audio Streams** | `0` (`--skip-audio`: user confirmed no audio work required) |

---

## 2. Phase 4 Pipeline Execution Summary

1. **Preconditions & VFI Backend (`RIFE VFI`, `rife49.pth`)**:
   - Verified all 16 canonical shot frame directories (`output/shots/<1A..8B>/frames/`, `480` total 8 fps frames at `768x432`).
   - Ran pre-Phase-4 2-frame MPS smoke test on `RIFE VFI` (`rife49.pth`, `multiplier=3`); passed with crisp 2D cartoon outlines (`0` fallbacks to `FILM VFI`).
   - Interpolated each shot `3x` (`28 -> 82`, `32 -> 94`) and repeated the final frame `2` times (`82 -> 84`, `94 -> 96`, total `1,440` frames), calling `POST /free` after every shot.
2. **Memory-Safe Chunked 1080p Resize, Subtitles & Shot Overlays (`43` chunks, `<= 48` frames/chunk)**:
   - Upscaled each chunk to `1920x1080` (`lanczos`) via `ImageResizeKJv2`.
   - Burned all **16 bottom-aligned subtitles** using KJNodes `CreateTextMask` (`TTNorms-Black.otf`) + `ImageCompositeMasked` over a semi-opaque dark safe-area bar (`y=924..1056`) across exact global 24 fps frame intervals `[round(start_s * 24), round(end_s * 24))` spanning `[0..1440)` seamlessly across shot cuts.
   - Burned shot-scoped KJNodes overlays:
     - Shot `4A` (`22.0s–26.0s`, frames `528..623`): `"SEARCH: how to look busy in a war"`
     - Shot `5A` (`30.0s–33.5s`, frames `720..803`): `"BATTERY 2%"`
   - Persisted `frame_0000.png`..`frame_1439.png` sequentially to `output/interpolated/final_frames/` (`4m35s` total for VFI + 43 resize/caption chunks).
3. **Visual Inspection of Final 1080p Frames**:
   - Inspected `frame_0010.png` (`1A`), `frame_0550.png` & `frame_0590.png` (`4A`), `frame_0750.png` (`5A`), `frame_1380.png` (`8B`), and interpolated `shots/1B/frames/frame_0001.png`: confirmed crisp bold 2D cartoon outlines, accurate `TTNorms-Black.otf` subtitle readability across shot transitions, and exact `4A`/`5A` HUD overlays.
4. **Batched H.264 MP4 Export (`VideoHelperSuite`)**:
   - Streamed `output/interpolated/final_frames/` (`1,440` PNGs) via `VHS_LoadImagesPath` + `VHS_BatchManager` (`frames_per_batch=48`, 30 batches) into `VHS_VideoCombine` (`format="video/h264-mp4"`, `frame_rate=24`, `pingpong=False`, `save_output=True`), completing in `84.81s` (`peak_comfy_rss=8,309.77 MB`, `min_free_ram=3,333.27 MB`, `0` OOMs) and moved atomically to `output/weakest_soldier.mp4`.

---

## 3. Deviations & Fallbacks vs. Original Prompt

| Area | Original Prompt | Actual Execution / Reason |
|---|---|---|
| **Audio Mux (`--skip-audio`)** | Load `audio/voice.m4a` via `VHS_LoadAudio` and mux into final MP4 | **Skipped by user decision**: User confirmed *"No audio work is required"*; `VHS_VideoCombine` ran with `audio=None` (`0` audio streams), recorded as `"audio_skipped": true` in `assembly_metadata.json`. |
| **Resolution / OOM Fallbacks** | `768x432` base (fallback `640x360` on OOM) -> `1920x1080` | **0 OOM fallbacks**: All 16 base shots rendered at full `768x432` and upscaled cleanly to `1920x1080`. |
| **VFI Backend** | RIFE (`rife49.pth`) with FILM (`film_net_fp32.pt`) fallback | **RIFE (`rife49.pth`) succeeded on all 16 shots** on Apple Silicon MPS with crisp 2D cartoon outlines (`0` FILM fallbacks needed). |
| **Face-Fix Modes (Phase 3)** | MediaPipe FaceMesh `FaceDetailer` with mask fallback | `MediaPipe-FaceMeshPreprocessor` -> `MediaPipeFaceMeshToSEGS` -> `DetailerForEach` (`drop_size=24`) succeeded on **10/13** face-fixed shots (`1B`, `2A`, `2B`, `3B`, `4A`, `4B`, `5A`, `6B`, `7B`, `8A`); KJNodes `CreateShapeMask` -> `MaskToSEGS` -> `DetailerForEach` fallback ran on **3/13** (`5B`, `6A`, `8B`); skipped on `1A`, `3A`, `7A`. |
| **IPAdapter & Motion Conditioning (Phase 3)** | `IPAdapterAdvanced` (`weight=0.7`) on Dozer shots | After Checkpoint 3/4 motion review, all 14 Dozer shots used gentler motion-preserving conditioning (`weight_type="weak input"`, `start_at=0.25`, `end_at=1.0`, `embeds_scaling="V only"`, `fuse_method="pyramid"`, `scale_multival=1.05`), raising inter-frame L1 motion diff from `~4.6–5.8` to `11.11–45.67`. |
| **Subtitle Font (`CreateTextMask`)** | System `.ttf` or KJNodes bundled font | Used KJNodes bundled `TTNorms-Black.otf` (verified directly against `/object_info["CreateTextMask"]`). |
| **ComfyUI Launch Flags for `VHS_BatchManager`** | `--lowvram` (`launch_comfyui.sh`) | Phase 3 used `--cache-none` for per-shot RAM isolation; `VHS_BatchManager` requires ComfyUI's node instance cache across requeues (`--cache-none` caused `Meta-Batch 1/nan` / `islice(-1)` on first export attempt), so ComfyUI was cleanly restarted via `scripts/launch_comfyui.sh` (`--enable-manager --lowvram`) for Phase 4 export. |
