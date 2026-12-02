# G2 milestone 1 video — E24-48500, Stage 1 Easy, dev seed 42152 (VID-1, governance G4)

Genuine renderer footage (patched Taisei gl33 renderer, Mesa llvmpipe, every presented frame captured by the
`m5_frame_probe.c` swap-indexed probe while the game played the agent's verified replay). Agent: E24
`research/rsi/evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_48500/model.pt` (sha256 `c41c68ca…2fe8`), wall
mask on, deterministic argmax, skills NONE. Episode: won (Stage 1 cleared), 1 death, 0 Bombs, 12,590 frames.

- `e24_48500_s1_42152_full.mp4` — the full episode, 640×480, 60 fps, 209.8 s, 29.8 MB.
- `e24_48500_s1_42152_boss_highlight.mp4` — 85.8 s: from 1 s before the boss phase starts to 1 s after the boss
  defeat, including the agent's one death (frame 10,111).
- `still_*.png` — decoded frames: boss-phase start, the death, "Spell Card captured!" at the defeat.

Provenance, checks and encoder settings: `research/rsi/evidence/vid1_milestone_video_20261202/` (README, result.json).
