# M32: replay + render gate for E17 aux_oracle_48700, dev seed 42152 (brief 2026-11-30-b, task M32)

Preregistration: ledger `T-20261128-126` (commit a1bc54f). Result: the next ledger event citing M32.
Driver: `research/rsi/m32_replay_render.py` (pure tests: `test_m32_replay_render.py`, CI-registered).
Agent (fixed a priori by the brief): E17 `aux_oracle_48700` (T-20261128-112), committed `model.pt`
sha256 `9e74437a…` (checked against the E17 SHA256SUMS before the run). The episode ran through E17's own
evaluation child (`e17_ppo_aux_oracle.cmd_eval_episode`, unchanged): Stage 1 Easy, Reimu A, deterministic
argmax, wall mask on, skills NONE, dev seed 42152. A read-only `TaiseiEnv` subclass logged positions and
bullets and saved the replay when the env closed.

## Acceptance: **PASS** (all brief conditions met)

| check | result |
|---|---|
| Pipeline check vs the committed `eval_42152` trace | **PASS**: 7,690 / 7,690 decisions, alive frames 7,490 = 7,490, **0** movement-action mismatches, **0** trace-row mismatches; report digest identical (17195459033137263555) |
| `.tsr` (23,254 B, sha256 `4e08621a…`) `taisei --verify-replay` | **rc 0**, no desync line |
| One-key tamper (EV_PRESS at frame 1003, key 2 → 0) | **rc 1**, `Frame 1200: replay desync detected! 0x0957 != 0x34b9` |
| Render check (T-74 rules, Stage 1) | **PASS**: unique sim→game frame offset **0**; **7,661 / 7,661** logged game frames reproduce the sim's player position (≤ 1e-3 px) and projectile count; laser counts equal (0 = 0, Stage 1 has no lasers) |
| Frames around the first hit | 7 stills (hit −60 / −40 / −25 / −10 / −3 / 0 / +15) + 7 trace overlays + a 4.0 s clip of the 241 genuine back-buffer frames 5833–6073 at 60 fps |

- First hit: action index 6011, post-step logical frame **6013**. The 15 sim frames with no game log entry are frames where the game had no active stage; every frame logged by the game matched.
- **What the frames show.** Stage 1 Easy with fairies on screen; HUD shows 2 lives left, score 173,536. The student moves left in short steps (x 280.8 → 271.3 px over frames 6008–6011). A slow enemy bullet (traced centre, magenta) comes down-right from the upper left (≈ +1.0, +2.3 px/frame) and runs into it. At hit −3 the traced bullet circle overlaps the traced player marker (green), on the white bullet sprite next to Reimu (`overlay_006010_hit-3.png`). The hit frame shows the red death flash; at +15 the player is at the respawn entry point below the playfield (traced y = 623).
- Report only: bullet pixel test on the 5 pre-hit stills (traced enemy-bullet centres vs 200 random playfield points; non-background pixel within max(3, ½·max collision axis) px): bullet hit rate 1.00 vs control 0.34. Only 2–3 enemy bullets were on screen in this window.
- Rendering: patched `build/src/taisei` (sha256 `883b3fbe…`), gl33 on Mesa llvmpipe under Xvfb, X11-enabled SDL3 `taisei-3.4.12`, with the `m5_frame_probe.c` LD_PRELOAD probe (`.so` sha256 `dbd9502e…`). The full 7,676-frame playback took 291 s (~26 fps). The PPM frames themselves are not committed (241 × 1.4 MB); their sha256 values are in `render/captured_ppm_sha256.txt`.

## Infrastructure failure (recorded, not evidence)

Render attempt 1 (`render_attempt1/`) captured only 64 of the 241 requested frames: `m5_frame_probe.c` had a fixed 64-entry capture list. All 7 stills were missing, so attempt 1 fails. Its mapping check was already clean: offset 0, 7,661/7,661 frames, 0 position or projectile mismatches. The fix raises only the capture-list capacity (`M5_MAX_CAPTURE 1024`); the probe's logging is unchanged. The render was then re-run once, with the same .tsr and executable.

## Budget

Simulator decisions: **7,690** (one episode; cap 50k). Besides that, the .tsr was played back 4 times in the game executable (2 × verify, 2 × render). Wall time for the whole task ≈ 20 min.

## Reproduce

`python research/rsi/m32_replay_render.py recompute research/rsi/evidence/m32_replay_render_20261130` re-derives the pipeline check and the render mapping check from committed files (pure; also run in CI). Native steps: `record`, `compare`, `verify`, `tamper`, `build-probe`, `render`, `check` (see the module docstring).

## Limits

- Single episode on a single seed (the brief's design). This is a replay/render gate, not a competence or survival claim.
- Stage 1 Easy has no lasers (T-75), so the laser part of the T-74 check is only 0 = 0.
- The bullet pixel test is a report-only proxy, not a hit-box measurement. The overlays are a visual check.
- The optional ride-along (E13 ORACLE-48500) was not run.
