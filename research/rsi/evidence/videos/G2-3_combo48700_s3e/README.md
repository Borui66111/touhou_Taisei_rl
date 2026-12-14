# G2 milestone 3 video — COMBO-48700, Stage 3 Easy, dev seed 42158 (VID-3, governance G4)

Genuine renderer footage (patched Taisei gl33 renderer, Mesa llvmpipe under Xvfb, every presented frame captured by
the `m5_frame_probe.c` swap-indexed probe while the game played the agent's verified replay). Agent: COMBO-48700 =
M75 `research/rsi/evidence/m75_scale_ppo_20261209/m75_arm_of_48700/cp3_model_phase107.pt` (sha256 `29329b3d…bebfb`)
+ the M81 test-time shield h* = 30, wall mask on, deterministic argmax, skills NONE (no Bombs). Episode: **won (Stage
3 Easy cleared)**, 2 deaths (both in the boss fight), 0 Bombs, 17,299 frames — the same episode as M85 CP2's
committed `cp2/s3/m75_arm_of_48700/combo/42158` (digest-equal), the lowest dev seed this agent clears on Stage 3 Easy.

- `combo48700_s3e_42158_full.mp4` — the full episode, 480×360, 60 fps, 288.3 s, 26.5 MB (640×480 did not fit 30 MB
  at VID-1's CRF settings; the first fitting setting in VID-1's order was 480×360 CRF 30).
- `combo48700_s3e_42158_boss_highlight.mp4` — 90.0 s from 1 s before the first death in the boss fight (sim frames
  9,783–15,183; boss Wriggle appears at 7,935, deaths at 9,843 and 13,492, boss defeat at 17,175), 640×480, CRF 23.
- `still_*.png` — decoded frames: boss appearance (7,935, +60), the first death (last alive frame 9,842 — Wriggle's
  "Firefly Sign" spell, lives 2 shown, Easy badge — and +30), and **"Spell Card captured!"** at D − 10 (17,165) and the
  defeat frame D (17,175).

Provenance, checks and encoder settings: `research/rsi/evidence/vid3_milestone_video_20261213/` (README, result.json).
