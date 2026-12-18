# Checkpoint 4 Report — All 16 Base Shots & 4x4 Contact Sheet (Motion-Balanced Edition)

**Status**: Complete — **STOPPED at Checkpoint 4 (awaiting user approval before Phase 4)**  
**Project Directory**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier`  
**Contact Sheet**: `output/contact_sheet.png` (`2010x1450`, 4x4 labeled grid across `1A`..`8B`)

---

## 1. Execution Summary & Motion Fix Rollout

- **All 16 canonical shots (`1A`..`8B`, 480 total 8 fps frames)** are saved under `output/shots/<id>/` at full **`768x432`** with **0 OOM fallbacks** (`oom_fallback_used = false` on all 16 shots).
- **Motion Fix Applied to All 14 Dozer/IPAdapter Shots (`1B`, `2A`–`2B`, `3B`–`8B`)**:
  - Following user approval of `1B_motion_gentle`, non-canonical test directories (`1B_pilot16`, `1B_motion_test`, original `1B`) were archived to `output/shots_archive/`, `1B_motion_gentle` was promoted cleanly to `output/shots/1B/`, shots `1A` and `3A` (no IPAdapter) were preserved untouched, and the remaining 13 Dozer shots (`2A`–`2B`, `3B`–`8B`) were re-rendered with:
    - `IPAdapterAdvanced`: `weight = 0.7`, `weight_type = "weak input"`, `start_at = 0.25`, `end_at = 1.0`, `embeds_scaling = "V only"`
    - `ADE_AnimateDiffUniformContextOptions`: `fuse_method = "pyramid"` (`16/4` context)
    - `ADE_MultivalDynamic`: `float_val = 1.05` (`scale_multival`)
    - `MediaPipeFaceMeshToSEGS`: `drop_size = 24`
  - **MPS Stability**: Per-shot clean ComfyUI restarts (`--lowvram --cache-none`) + Stage-1 watchdog (`840s` / `300s`) kept every shot running cleanly at `768x432` without swap stalls.
- **Aggregate Metrics**:
  - **Total Frames Rendered**: `480` (`8 x 28` + `8 x 32` @ 8 fps)
  - **Total Render Time (sum across active 16 shots)**: `10,290.58s` (`171.51 min`; Stage 1 `5,279.86s`, Stage 2 `4,990.66s`)
  - **Peak ComfyUI RSS Observed**: `7,192.06 MB` (on `2B`)
  - **Minimum Free System RAM Observed**: `211.38 MB` (on `3A` prior to per-shot restarts; `607.55 MB`–`1,047.97 MB` across all 14 motion-updated shots)
  - **Inter-Frame Motion (`mean` pixel L1 diff)**: `11.11`–`45.67` across all 14 Dozer shots (eliminating the `~4.6–5.8` static slideshow lock from the initial run), alongside `18.69` on `1A` and `14.74` on `3A`.

---

## 2. Per-Shot Results (`1A`..`8B`)

| # | `id` | Frames | Res | Camera LoRA | Seed | IPAdapter / Motion | Face-Fix (`mediapipe_frames`) | Inter-Frame Diff (`mean / min / max`) | Stage 1 | Stage 2 | Total | OOM FB | Peak RSS | Min Free RAM |
|---:|---|---:|---|---|---:|---|---|---|---:|---:|---:|:---:|---:|---:|
| 1 | `1A` | 28 | `768x432` | `PanLeft` | `1001` | `no_ipadapter` | `skipped` (`0`) | `18.69 / 14.37 / 42.39` | `235.43s` | `0.00s` | `235.53s` | No | `2,755.17 MB` | `642.83 MB` |
| 2 | `1B` | 28 | `768x432` | `none` | `1002` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`27`) | `19.86 / 4.63 / 46.39` | `235.65s` | `336.61s` | `573.78s` | No | `4,453.39 MB` | `796.05 MB` |
| 3 | `2A` | 28 | `768x432` | `none` | `1003` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`28`) | `21.28 / 7.43 / 66.25` | `240.27s` | `548.59s` | `790.44s` | No | `6,685.67 MB` | `960.84 MB` |
| 4 | `2B` | 28 | `768x432` | `ZoomIn` | `1004` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`17`) | `22.39 / 10.83 / 65.19` | `236.60s` | `157.47s` | `395.37s` | No | `7,192.06 MB` | `1,047.97 MB` |
| 5 | `3A` | 32 | `768x432` | `PanRight` | `1005` | `no_ipadapter` | `skipped` (`0`) | `14.74 / 8.61 / 26.85` | `531.73s` | `0.00s` | `532.10s` | No | `3,214.55 MB` | `211.38 MB` |
| 6 | `3B` | 32 | `768x432` | `none` | `1006` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`32`) | `11.11 / 4.13 / 37.28` | `338.75s` | `587.84s` | `928.15s` | No | `6,780.09 MB` | `677.67 MB` |
| 7 | `4A` | 32 | `768x432` | `ZoomIn` | `1007` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`23`) | `32.46 / 17.08 / 66.48` | `365.15s` | `471.29s` | `838.00s` | No | `5,246.23 MB` | `607.55 MB` |
| 8 | `4B` | 32 | `768x432` | `none` | `1008` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`32`) | `20.54 / 3.45 / 49.80` | `447.67s` | `652.22s` | `1,101.53s` | No | `5,490.11 MB` | `791.42 MB` |
| 9 | `5A` | 28 | `768x432` | `none` | `1009` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`28`) | `15.04 / 2.97 / 45.44` | `246.07s` | `775.51s` | `1,023.14s` | No | `4,889.67 MB` | `793.92 MB` |
| 10 | `5B` | 28 | `768x432` | `ZoomOut` | `1010` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `kjnodes_mask` (`0`) | `39.72 / 14.50 / 78.78` | `261.17s` | `191.84s` | `454.11s` | No | `4,975.95 MB` | `899.22 MB` |
| 11 | `6A` | 28 | `768x432` | `none` | `1011` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `kjnodes_mask` (`0`) | `13.95 / 4.28 / 50.75` | `230.32s` | `167.14s` | `398.59s` | No | `5,202.42 MB` | `1,043.73 MB` |
| 12 | `6B` | 28 | `768x432` | `TiltUp` | `1012` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`4`) | `43.66 / 29.01 / 73.41` | `270.99s` | `42.99s` | `315.19s` | No | `4,983.61 MB` | `706.02 MB` |
| 13 | `7A` | 32 | `768x432` | `none` | `1013` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `skipped` (`0`) | `17.56 / 3.83 / 33.34` | `395.96s` | `0.00s` | `396.27s` | No | `5,425.70 MB` | `875.06 MB` |
| 14 | `7B` | 32 | `768x432` | `ZoomIn` | `1014` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`31`) | `45.67 / 23.32 / 72.60` | `431.20s` | `507.80s` | `940.61s` | No | `5,865.94 MB` | `706.50 MB` |
| 15 | `8A` | 32 | `768x432` | `none` | `1015` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `mediapipe` (`31`) | `13.18 / 5.55 / 38.74` | `460.42s` | `369.92s` | `832.44s` | No | `5,693.16 MB` | `796.28 MB` |
| 16 | `8B` | 32 | `768x432` | `ZoomOut` | `1016` | `weak input` (`0.25..1.0`, `1.05x`, `pyramid`) | `kjnodes_mask` (`0`) | `37.40 / 16.21 / 64.69` | `352.48s` | `181.44s` | `535.33s` | No | `3,679.28 MB` | `875.38 MB` |

All 16 canonical directories under `output/shots/<id>/` were verified via `is_shot_complete` (exact `28` or `32` non-empty PNG frames, `<id>.mp4`, `preview_grid.png`, and `metadata.json`), with test/backup directories cleanly archived under `output/shots_archive/`.

---

## 3. Visual Inspection (`output/contact_sheet.png`)

- **Huge Composition & Character Improvement**: Replacing `start_at=0.0, linear` with `start_at=0.25, weak input, pyramid, scale=1.05` broke the 3-standing-portrait clone lock across all Dozer shots:
  - Dozer now wears his green army helmet across shots (`1B`, `2A`, `4B`, `7A`, `8A`), with distinct framing per scene (`2B` under umbrella, `4B`/`5A` crisp close-ups, `7A` straining with gloved fist, `8A` sunset close-up, `1B`/`2A`/`3B`/`4A` with soldiers/camp/jungle context).
  - MediaPipe detected real character faces on **10 of 13** face-fixed shots (up from 3 previously), cleanly enhancing facial detail.
  - Wide/action shots `5B`, `6A`, `6B`, `8B` focus on vehicles/machinery/environment (`6A`/`8B` vehicles/tech in warm-cool cartoon palette; `1A` and `3A` army wides remain crisp and untouched).

---

## 4. Next Action Required (Checkpoint 4)

Please review `output/contact_sheet.png` (and any per-shot `output/shots/<id>/<id>.mp4` previews) and confirm whether to proceed to **Phase 4** (`assemble_final.py` -> 24 fps interpolation, KJNodes captions + `4A`/`5A` overlays, `1920x1080` Lanczos export, no audio muxing per user decision).
