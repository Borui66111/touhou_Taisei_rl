# G2 milestone 2 video — COMBO-48500, Stage 1 Hard, dev seed 42154 (VID-2, governance G4)

Genuine renderer footage (patched Taisei gl33 renderer, Mesa llvmpipe under Xvfb, every presented frame captured by
the `m5_frame_probe.c` swap-indexed probe while the game played the agent's verified replay). Agent: COMBO-48500 =
M75 `research/rsi/evidence/m75_scale_ppo_20261209/m75_arm_of_48500/cp3_model_phase107.pt` (sha256 `57a8e07c…7030`)
+ the M81 test-time shield h* = 30, wall mask on, deterministic argmax, skills NONE. Episode: **won (Stage 1 Hard
cleared)**, 1 death, 0 Bombs, 13,921 frames — the same episode as M89 CP2's committed `42154` (digest-equal).

- `combo48500_s1hard_42154_full.mp4` — the full episode, 640×480, 60 fps, 232.0 s, 23.8 MB.
- `combo48500_s1hard_42154_boss_highlight.mp4` — 90.0 s: the last 90 s of the boss fight, to 1 s after the boss
  defeat (sim frames 8,457–13,857; boss appears at 7,856, defeat at 13,797). The one death (frame 6,213) is before
  the boss and shown in the stills.
- `still_*.png` — decoded frames: the death (last alive frame 6,212, +30), boss appearance (7,856, +60), and
  "Spell Card captured!" at D − 10 (13,787) and the defeat frame D (13,797).

Provenance, checks and encoder settings: `research/rsi/evidence/vid2_milestone_video_20261210/` (README, result.json).
