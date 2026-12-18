# Shot `1B` Motion Fix Comparison Report (`1B` vs `1B_motion_test` vs `1B_motion_gentle`)

**Status**: Complete — **Ready for user review (existing `output/shots/1A`..`8B` untouched)**  
**Recommended Candidate**: `output/shots/1B_motion_gentle/`  
**Preview Video (8 fps)**: `output/shots/1B_motion_gentle/1B_motion_gentle.mp4`  
**Preview Grid**: `output/shots/1B_motion_gentle/preview_grid.png`

---

## 1. Tested Configurations (Without Modifying `scenes.json` or `1A..8B`)

All runs kept mandatory `scenes.json` settings intact (`768x432`, `8 fps`, context `16/4`, `4` steps, `euler`, `sgm_uniform`, `cfg=1.5`, `beta_schedule="sqrt_linear (AnimateDiff)"`, `ipadapter_weight=0.7`, `seed=1002`), varying only IPAdapter conditioning schedule/layer curve, AnimateDiff context fuse method, `ADE_MultivalDynamic` (`scale_multival`), and `MediaPipeFaceMeshToSEGS` `drop_size`:

1. **Original `1B`**: `start_at=0.0`, `weight_type="linear"`, `fuse_method="flat"`, `motion_scale=1.0`, `drop_size=1`
2. **`1B_motion_test` (Aggressive)**: `start_at=0.25`, `weight_type="style transfer"`, `fuse_method="pyramid"`, `motion_scale=1.25`, `drop_size=1`
3. **`1B_motion_gentle` (Balanced)**: `start_at=0.25`, `weight_type="weak input"`, `fuse_method="pyramid"`, `motion_scale=1.05`, `drop_size=24`

Executed for `1B_motion_gentle`:
```bash
venv/bin/python scripts/render_shots.py \
  --shot 1B --output-key 1B_motion_gentle \
  --motion-scale 1.05 --ipadapter-weight-type "weak input" \
  --ipadapter-start-at 0.25 --fuse-method pyramid --drop-size 24 \
  --stage1-watchdog 840 --ksampler-stall 300
```

---

## 2. Three-Way Quantitative Comparison (`1B`, `28 frames @ 768x432`)

| Metric | Original `1B` | `1B_motion_test` | `1B_motion_gentle` |
|---|---:|---:|---:|
| **Resolution / OOM Fallback** | `768x432` (`false`) | `768x432` (`false`) | `768x432` (`false`) |
| **Stage 1 Duration** | `276.38s` | `227.92s` | **`235.65s`** |
| **Stage 2 Duration (`DetailerForEach`)** | `67.73s` (`1` frame) | `898.50s` (`28` frames, `drop_size=1`) | **`336.61s`** (`27` frames, `drop_size=24`) |
| **Total Duration** | `349.24s` | `1,128.01s` (`18m 48s`) | **`573.78s` (`9m 34s`)** |
| **Peak ComfyUI RSS** | `3,635.48 MB` | `4,604.17 MB` | **`4,453.39 MB`** |
| **Min Free System RAM** | `605.66 MB` | `1,000.06 MB` | **`796.05 MB`** |
| **Face-Fix Mode (`mediapipe_frames`)** | `mediapipe` (`1/28`) | `mediapipe` (`28/28`) | **`mediapipe` (`27/28`)** |
| **Inter-Frame Pixel Diff (`mean`)** | `5.83` (frozen) | `55.36` (too fast/morphy) | **`19.86`** (matches `1A`'s `18.69`) |
| **Inter-Frame Pixel Diff (`min`)** | `1.39` | `29.33` | **`4.63`** |
| **Inter-Frame Pixel Diff (`max`)** | `31.89` (seam jump) | `87.02` | **`46.39`** |

---

## 3. Visual Inspection (`1B_motion_gentle`)

Inspected `output/shots/1B_motion_gentle/preview_grid.png` and frames `frame_0000.png`, `frame_0012.png`, `frame_0024.png`:
- **Character Likeness & Uniform**: Clear 2D hand-drawn cel-shaded cartoon style with Dozer's **green army helmet**, **olive uniform**, **messy black hair**, and **sleepy/half-closed eyes** — plus helmeted background soldiers appearing in `frames 16–27` (much closer to the `1B` prompt than the original 3-standing-portraits lineup).
- **Motion Balance**: Inter-frame mean diff (`19.86`) sits right alongside `1A` (`18.69`) and `3A` (`14.74`) rather than the frozen `5.83` of original `1B` or the `55.36` morphing of `1B_motion_test`. Dozer turns and lowers his head across `frames 0–13` and holds a clean sleepy 3/4 pose with subtle motion across `frames 15–27` (`diffs 4.6–15.7`).
- **Context Seam Note**: A single moderate angle transition remains around frame `13->14` (`46.39`, transitioning from frontal turn to 3/4 view with background soldiers), though far less abrupt than `1B_motion_test` (`87.02`).
- **Stage 2 Speedup**: Setting `--drop-size 24` filtered out tiny background false-positive contours while keeping `27/28` MediaPipe face detections, cutting Stage 2 time by `62.5%` (`336.61s` vs `898.50s`).

---

## 4. Files Produced

- `output/shots/1B_motion_gentle/1B_motion_gentle.mp4`
- `output/shots/1B_motion_gentle/preview_grid.png`
- `output/shots/1B_motion_gentle/frames/frame_0000.png` .. `frame_0027.png`
- `output/shots/1B_motion_gentle/metadata.json`
- `docs/motion_fix_1B_report.md`
