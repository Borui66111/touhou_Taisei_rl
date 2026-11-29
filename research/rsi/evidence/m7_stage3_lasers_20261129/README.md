# M7: Stage 3 Easy lasers. Coverage, render-vs-export check, zero-shot H7 (brief 2026-11-29-c, task M7)

Preregistration: ledger `T-20261128-78` (commit 3143c59, CI 46233710240 green). Result: `T-20261128-79`.
Driver: `research/rsi/m7_stage3_lasers.py`. Steps 1–2 reuse `m5_laser_coverage.py` (`episode`, `render`, `check`) without changes.
Rebuilt simulator (public Taisei 5668c41b + patch), library sha256 `702a325e…` (fresh build in this session). Reimu A, 1-frame actions, 10k-frame cap, deterministic, skills NONE, one process per episode. Only dev seeds were used.

## Step 1: coverage (E2 teacher, Stage 3 Easy)

| episode | seed | decisions | alive frames | deaths | frames with lasers | first laser (logical frame) | laser frame range | max lasers / points |
|---|---:|---:|---:|---:|---:|---:|---|---|
| S1 | 42152 | 4,129 | 3,929 | 3 (game over) | 711 | **1179** | 1179–1889 (all collision-active) | 36 / 650 |
| S2 | 42153 | 4,134 | 3,934 | 3 (game over) | 711 | **1179** | 1179–1889 (all collision-active) | 36 / 650 |

The source predicted the first laser near stage frame 880 plus the intro offset, and it appeared at logical frame 1179. Only one laser segment falls inside these episodes. The Normal fallback was not needed. Raw laser export for every observation: `S{1,2}.lasers.jsonl.gz`. Replays: `S{1,2}.tsr`.

## Step 2: export vs renderer, **PASS** (self-consistent vs renderer; there is no original-simulator laser reference)

S1.tsr was played back in the patched game (`build/src/taisei`, gl33, Mesa llvmpipe, Xvfb, X11 SDL3 taisei-3.4.12) with the `m5_frame_probe.c` LD_PRELOAD probe (`.so` sha256 `cda93bfb…`).
- Sim-to-game frame offset: unique, **0**. 1,775/1,775 logged frames reproduce the player position and projectile count.
- Game laser count equals the sim laser count on **1,775/1,775** frames (0 mismatches).
- Pixel test at sim frames 1245 / 1509 / 1772 (10/50/90% of the active-laser frames): hit rates 1.000 / 0.978 / 0.937, overall **0.977**. The random-point control rate is 0.138. Both T-74 thresholds are met (≥ 0.8 and ≥ control + 0.4).
- Frames: `render/frame_00{1245,1509,1772}.{ppm,png}` (real back-buffer frames; the green curved shapes are the lasers). `render_check.json` is reproduced by `m5_laser_coverage.py check` on the pruned directory. The ±3 neighbour frames were deleted; their sha256 values are in `render/ppm_neighbors_sha256.txt`.

## Step 3: zero-shot baseline, Stage 3 Easy, dev seeds 42152–42159

| arm | mean alive | deaths | clears / 10k timeouts | Bombs | frames w/ active laser | fatal | laser-proximate | both | bullet-only | neither | share | fatal outward-wall |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| teacher | 3802.2 | 24 | 0 / 0 | 0 | 5,158 | 24 | 0 | 0 | 24 | 0 | 0.000 | 0 |
| heuristic | 907.1 | 24 | 0 / 0 | 0 | 0 | 24 | 0 | 0 | 24 | 0 | 0.000 | 8 |
| E8 child-48600 | 1897.9 | 24 | 0 / 0 | 0 | 3,288 | 24 | 0 | 0 | 23 | 1 | 0.000 | 1 |
| E8 child-48700 | 1735.9 | 24 | 0 / 0 | 0 | 4,036 | 24 | 1 | 3 | 18 | 2 | 0.042 | 3 |

**H7: INDETERMINATE** under the preregistered rule. The teacher's share is 0.000. Child-48600's share (0.000) is ≤ the teacher's, but child-48700's (0.042) is above it. That is a split, and neither child reaches +0.15.
- Laser-near deaths (clearance < 24 px) for child-48700: 4, on seeds 42153 / 42156 / 42157 / 42158, at clearances 0.7 / 19.7 / 0.0 / 1.6 px. Three of them also had a bullet inside the bullet proxy. Child-48600's six deaths with lasers present all had clearance ≥ 92 px. The teacher has one such death (121 px). The heuristic dies before any laser appears (≈ frame 907 < 1179).
- Report only: per-seed values, death events with clearances, and the full audit v2 per arm are in `result.json`.
- Decisions spent: teacher 32,018 (survey 8,263 + eval 23,755; cap 100k), heuristic 8,857, child-48600 16,783, child-48700 15,487 (cap 80k each). 30 eval jobs, all rc 0, max 10.2 s. No seed was skipped.
- `python research/rsi/m7_stage3_lasers.py recompute research/rsi/evidence/m7_stage3_lasers_20261129` returns `result_reproduced: true` (pure, no simulator).

## Ride-along (reported separately; not part of H7)

E8 child-48600, Stage 1 Easy, seed 42152 (`rideon/`), run before the preregistration as its pipeline check:
- It reproduced 8,268 alive frames / 8,468 decisions / 3 deaths, and its trace is identical to the committed T-73 trace.
- The .tsr (26,609 B) plays back with the probe. 7,626/7,626 logged game frames match the trace at offset 0.
- Rendered frames: `rideon/render/frame_00{0847,4235,7623}.png` (Cirno, Stage 1 Easy, Reimu).
- This covers the replay and the ≥ 3 rendered frames that the brief requires before any promotion request.

## Limits

- The damage source is not observed. The classes are pre-step proximity proxies: the nearest laser point sample (not segment geometry) and the linear bullet proxy.
- All arms die early on Stage 3 Easy: every episode is a 3-death game over. Per episode, the children see on average 411 (48600) and 505 (48700) frames with an active laser, against the teacher's 645 (the segment spans 711 frames), so their laser exposure is short. With 24 deaths per arm the shares rest on small counts.
- The students were trained on Stage 1 only. Their Stage 3 deficit (about 0.5× the teacher's alive frames) is mostly bullet-proximate deaths, not laser deaths.
