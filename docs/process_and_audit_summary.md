# "Humanity's Weakest Soldier" — Process Documentation & Swarm Audit Summary

**Project Directory**: `/Users/nawaidsiddiquirasha/Documents/Antigravity Projects/Weakest Soldier`  
**Hardware / OS**: MacBook Air (Apple M5, 16 GB Unified RAM), macOS 26.6  
**Last Updated**: 2026-12-17

---

## 1. End-to-End Pipeline Process Completed

### Phase 1: Environment & Model Setup (`docs/checkpoint1_report.md`)
- Installed **ComfyUI `0.49.0`** inside `venv/` (`Python 3.11.18`, `PyTorch 2.15.0` with MPS enabled, `PYTORCH_ENABLE_MPS_FALLBACK=1`, `--enable-manager`).
- Installed the exact **9 allowed node packs** (`1,983` nodes loaded, `0` errors):
  1. `ComfyUI-Manager`
  2. `comfyui_controlnet_aux`
  3. `ComfyUI-AnimateDiff-Evolved`
  4. `ComfyUI-VideoHelperSuite`
  5. `ComfyUI-Advanced-ControlNet`
  6. `ComfyUI-Impact-Pack`
  7. `ComfyUI-Frame-Interpolation` (installed with `requirements-no-cupy.txt`, skipping NVIDIA-only `cupy`)
  8. `ComfyUI-KJNodes`
  9. `ComfyUI_IPAdapter_plus`
- Downloaded official SD 1.5 cartoon checkpoint (`toonyou_beta6.safetensors`), `animatediff_lightning_4step_comfyui.safetensors`, 5 Motion LoRAs (`PanLeft`, `PanRight`, `TiltUp`, `ZoomIn`, `ZoomOut`), ControlNet 1.1 OpenPose & Depth, `ip-adapter-plus_sd15.safetensors`, `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`, `rife49.pth`, `film_net_fp32.pt`, and `face_landmarker.task` (`12.83 GB` total at Checkpoint 1, under the `20 GB` cap).

### Phase 2: Character Sheet (`docs/checkpoint2_report.md`)
- Generated 4 views (`view_1_front.png`, `view_2_side.png`, `view_3_three_quarter.png`, `view_4_face_closeup.png`) and `output/character_sheet/character_sheet_grid.png` via `scripts/generate_character_sheet.py`.
- User selected **Views 1, 2, and 3**, staged as `input/dozer_ref_1.png`, `input/dozer_ref_2.png`, and `input/dozer_ref_3.png`.

### Phase 3: Shot Generation & Motion Tuning (`docs/checkpoint3_report.md`, `docs/checkpoint4_report.md`, `docs/motion_fix_1B_report.md`)
- Built `scenes.json` (`16` shots `1A`–`8B`, `480` frames total at `8 fps`, `768x432`, seeds `1001..1016`, context `16`, overlap `4`, `4` steps, `euler`, `sgm_uniform`, `CFG 1.5`, `beta_schedule: "sqrt_linear (AnimateDiff)"`).
- Completed 16-frame `1B` pilot (`214.56s`, `0` OOM fallbacks) and full 16-shot render (`0` OOM fallbacks via per-shot ComfyUI restarts with `--lowvram --cache-none`).
- Diagnosed static poses on IPAdapter shots (`mean diff ~4.6–5.8`) and tested gentler motion settings on `1B_motion_gentle` (`motion_scale=1.05`, `weight_type="weak input"`, `start_at=0.25`, `fuse_method="pyramid"`, `drop_size=24`, raising `mean diff` to `19.86`). Re-rendered all 13 remaining Dozer shots with those settings and rebuilt `output/contact_sheet.png`.

### Phase 4: Assembly, Text Removal & Background Audio (`docs/checkpoint5_report.md`)
- Interpolated all 16 shots `3x` with `RIFE VFI` (`rife49.pth`) on MPS (`0` fallbacks to `FILM`), padded last frames to `84`/`96` frames (`1,440` frames = `60.0s` @ `24 fps`), resized to `1920x1080` (Lanczos), and exported H.264 MP4 via `VideoHelperSuite`.
- Per user feedback on 2026-12-17:
  - Added `--no-captions` and `--no-overlays` to `scripts/assemble_final.py` and re-assembled clean text-free `1920x1080` frames from `output/interpolated/shots/`.
  - Saved uploaded background music to `audio/background.mp3` and muxed it (`AAC`, `48000 Hz`, `stereo`, `192 kbps`, `60.0s`) into `output/weakest_soldier.mp4` (`75,258,939` bytes / `71.77 MiB`, `1920x1080`, `24 fps`, `1,440` frames).

---

## 2. Swarm Audit: Mistakes Identified in Current Version (For Tomorrow's Rebuild)

1. **Wrong Character Expression & Archetype**
   - `toonyou_beta6.safetensors` + neutral `character_sheet` references (`dozer_ref_1..3.png`) produced a stern, handsome anime hero instead of a **tired, gloomy, lazy cartoon underdog** with half-closed sleepy eyes, dark eye bags, oversized tilted helmet, and cracked phone.
   - `NEGATIVE` lacked tokens suppressing `serious, stoic, neutral expression, handsome, anime`.
   - `DetailerForEach` (`cfg: 5.5`, `denoise: 0.25`) re-denoised faces per-frame using the static `DOZER` prompt, erasing shot-specific emotions (`horrified` in `5A`, `smiling` in `7B`).

2. **Missing Focal Character / Clones / Vehicles**
   - `scripts/build_scenes.py` omitted `1boy, solo, single character` on solo shots, and unmasked global `IPAdapterAdvanced` cloned Dozer onto background soldiers in crowd shots (`1A`, `1B`, `2A`, `3A`, `4A`, `4B`).
   - `"cold steel enemies"` in global `STYLE` injected tanks/mechs into solo shots (`5B`, `6A`, `6B`, `8B`).
   - Mid-sentence `DOZER` string replacement broke CLIP syntactic binding.

3. **"GIF Transition" Feel & Lack of Scripted Acting**
   - `4-step` AnimateDiff-Lightning at `CFG 1.5` had too little guidance/motion capacity to act out script beats (sleeping on backpack, throwing shovel, eating banana, pulling giant plug, army turning around).
   - `input/` had no `input/<id>.mp4` OpenPose motion drivers, and `allow_depth_controlnet` was `False` on all 14 Dozer shots.
   - `context_length: 16`, `overlap: 4` caused mid-shot morphs/resets, and `RIFE 3x` + 2-frame tail freeze created cut stutters.

4. **Framing & CLIP Token Truncation**
   - Concatenating `STYLE + DOZER + shot + camera + composition_cue` exceeded CLIP's 77-token limit, truncating `camera` angles and `COMPOSITION_RULE` at the end so shots collapsed to tight busts.

---

## 3. Recommended Plan for Tomorrow
1. **Rebuild Character Sheet**: Use tired/gloomy cartoon cues (`dark eye bags, droopy eyelids, exhausted slouch, gloomy frown, oversized tilted helmet`), block `serious, stoic, handsome, anime` in `NEGATIVE`, and confirm Dozer's look before rendering shots.
2. **Fix Prompts & Subject Isolation**: Remove `"cold steel enemies"` from global `STYLE`, place `camera + shot size` first within 77 tokens, add `1boy, solo` to solo shots, and use regional/masked IPAdapter on crowd shots.
3. **Drive Real Acting**: Add `input/<id>.mp4` OpenPose blocking for physical acting beats, upgrade from `4-step CFG 1.5` to `8-step` or a full SD1.5 motion module (`20+` steps, `CFG 6–7`), lower IPAdapter weight (`0.4–0.5`, `start_at: 0.25–0.35`), and disable `DetailerForEach` on wide/medium shots.

---

## 4. Locked User Feedback & Requirements for Next Rebuild
- **Recommended Architecture (Option B)**: Hybrid 2D articulated/layered character sprites + ComfyUI cel-shaded backgrounds + optional low-denoise AI polish + `RIFE` `24 fps` smoothing.
- **Focal Character & Cast**: Dozer must be the clear spotlight with a **tired, gloomy look** and **6 expressive facial states** (`gloomy_baseline`, `asleep_relaxed`, `deadpan_serious`, `horrified_strain`, `relieved_smile`, `awkward_proud`). Supporting characters (**Sergeant `2A`**, **Officer `4B`**, **General `8A`**, and **Background Army**) must be visually distinct—zero clones.
- **100% Animated, Non-Static Rule**: Every single shot (`1A`–`8B`) must have continuous articulated character movement, facial acting, prop interaction, and animated environments across all frames—**no static holds, no sliding cutouts, and no frozen tail-frame repeats at cuts**.
- **Audio & Text**: Use `audio/background.mp3` (`60s`) with **no narrator/dialogue captions and no screen text overlays** (`--no-captions --no-overlays`).
- **Pause for Approval**: First build and show Dozer's tired/gloomy character & expression sheet (plus supporting cast) for approval before rendering shots, then test 1 pilot shot before rendering all 16.

