# Humanity's Weakest Soldier

Local ComfyUI + Apple Silicon (MPS) video pipeline for the 60-second 2D comedy **"Humanity's Weakest Soldier"** (`1920x1080`, `24 fps`, `1,440` frames).

## Contents
- `scenes.json` — 16-shot (`1A`–`8B`) timeline, camera LoRAs, seeds, and render settings
- `scripts/` — Setup, character sheet generation, shot rendering, contact sheet builder, 3x RIFE interpolation & final VHS export, and verification
- `tests/` — ComfyUI health, scene spec, and media output tests
- `docs/` — Checkpoint reports (`1`–`5`), `1B` motion diagnosis, and process/audit summary
- `input/` — Selected Dozer IPAdapter reference views (`dozer_ref_1..3.png`)
- `audio/` — Background music (`background.mp3`)
- `output/` — Character sheet, 4x4 contact sheet, per-shot preview clips/grids, `download_manifest.json`, and `weakest_soldier.mp4`

> **Note**: `venv/`, `ComfyUI/`, AI model weights (`~9.1 GB`), and raw PNG frame caches are excluded via `.gitignore`. Run `python scripts/setup_env.py` to reinstall ComfyUI, the 9 allowed node packs, and models listed in `output/download_manifest.json`.
