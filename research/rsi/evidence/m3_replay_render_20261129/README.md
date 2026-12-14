# M3: replay and rendered-frame gate, E7-48700 and the E2 teacher on seed 42152 (T-20261128-71)

The first playable, genuinely rendered evidence of E7 behaviour. Stage 1 Easy, Reimu A, no skills, deterministic argmax, rebuilt simulator. All commands, exit codes and sha256 values are in `manifest.json`.

## Result

| | E7 DAgger seed 48700 | E2 risk teacher |
|---|---|---|
| env alive frames (T-66) | 4797 (match) | 3184 (match) |
| `.tsr` bytes / sha256 | 15,623 / d5f347c8… | 11,490 / 27d6bbbd… |
| `taisei --verify-replay` (official build) | rc 0, no desync | rc 0, no desync |
| desync checks passed (developer build) | 17, frames 0–4800 | 12, frames 0–3300 |
| rendered playback | completes, game rc 0 | completes, game rc 0 |
| deaths: env / HUD | 3 / 3 (lives 2→1→0, then game over) | 3 / 3 |
| first hit: env logical frame | 3664 | 1997 |
| first hit: from replay | unknown (no frame clock in render) | unknown |
| episode length: env / replay | 4983 / in [4800, 5100) | 3370 / in [3300, 3600) |

**Negative control.** Changing one recorded key press (frame 1150) makes the official verifier fail: "Frame 1200: replay desync detected", rc 1. Re-compressing the replay without changes still verifies. So verification is sensitive to inputs, and the pass above is meaningful.

**Frames.** The `*_vfNNNNN_offK.png` files are the 800×600 game window, K video frames (30 fps capture) from the first HUD lives drop. The death is counted 12 game frames after the hit, so the red hit flash appears in the frames just before that drop. In the `*_trace_overlay_*.png` frames, the env-trace player position at the first hit is drawn in green on the rendered pre-hit frame. It lands on the player sprite in both runs; this is a visual check, not a pixel measurement. `*_first_hit_clip.mp4` is an 8 s clip around the first hit.

**What the frames show.** The teacher is hit at the bottom right by a converging stream of yellow bullets. E7 is hit during Cirno's spell card, pressed against the right playfield edge (trace x = 0.967, the boundary). Arrow-shaped bullet streams close in, and the student has no route away from the wall.

## How it was produced

- Simulation and verification use the `build_rebuilt_sim.sh` executable with the headless SDL3 (taisei-3.4.12, X11 off).
- Rendering uses the same executable with an X11-enabled build of the same SDL3 tag and commit, loaded via `LD_LIBRARY_PATH`. It runs on the gl33 backend on Mesa llvmpipe under Xvfb, captured with `ffmpeg -f x11grab`.
- A developer build of the same patched checkout was used only for `tsrtool info` (seed 42152, Stage 1, ReimuA, Easy, 2 starting lives) and the debug-level desync-check log.
- Full-length renders (41 MB and 70 MB) are not committed; their sha256 values are in the manifest.

## Limits

- The exact first-hit frame and episode length cannot be read from the render or the replay, so they are marked `unknown`; only bounds and visual consistency are claimed.
- `tsrtool` reports "Final lives used (this stage): 0" despite 3 deaths. The final-stat fields written by `save_replay` are therefore not used as evidence. This is a recorded discrepancy, not yet diagnosed.
- Rendering is software and frame-locked at about 15–21 game fps, slower than real time. The game's behaviour is unaffected (the replay is input-driven), but wall-clock timing in the videos is not game time.
- One seed per policy. This is a correspondence gate, not a competence measurement.
