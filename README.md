# Taisei RL

**Full Taisei app with HN-107:** [Build and run the normal game](FULL_GAME.md).

**Lightweight Windows HN-107 demo / local worker:** [From checkout to live gameplay](WINDOWS_LIVE_DEMO.md). For the older controller, see [legacy Windows setup](my_test/README_WINDOWS.md).

> **Branch roles:** Use `main` for the Windows demo. Research, experiments, and scheduled jobs remain on `research/rsi-automation-v1`.

## Current best (research results synced into `main` on 2026-12-27)

Synced from `research/rsi-automation-v1` @ `1e213e5`. Every number below is from a committed evidence folder on that branch; all are audited except M202, which is marked.

- **Best whole game: M195, "hold every Bomb for the hit".** Whole Lunatic game on one credit, 48 starts, paired against the previous best (M192) on the same starts: **48/48 cleared on both, 281 lives lost against 339** (ratio 0.829, paired bootstrap 95 % upper bound 0.894). On the 24 games not used at the mid-way checkpoint the ratio is 0.885 (upper bound 0.981), so treat that as the out-of-sample figure. The agent is the full stack: policy MOVE on Stages 1–5, SAFE-215 on Stage 6, fixed rules and a look-ahead shield, with every Bomb kept for a death-bomb. Evidence: [`research/rsi/evidence/m195_wg_dbonly_20261224/`](research/rsi/evidence/m195_wg_dbonly_20261224/), ledger `T-20261128-662`.
- **Runs on the rebuilt simulator, not as a live controller.** The shield looks ahead by forking the simulator, and MOVE reads simulator values that are not on screen (predicted laser hit times). The live demos on this branch therefore still use HN-107 (policy alone).
- **Where the remaining deaths are:** 242 of M195's 281 lost lives are in Stages 5–6, and almost all late boss-side deaths happen during spell cards. A few specific spell cards hold a large share, and that holds on games the selection never saw (M200 and M203: [`m200_boss_phase_20261225/`](research/rsi/evidence/m200_boss_phase_20261225/), [`m203_cells_oos_20261225/`](research/rsi/evidence/m203_cells_oos_20261225/)).
- **Same rule on Hard: M202 (2026-12-27, NOT yet audited).** Whole Hard game on one credit, 48 starts, against the Hard composition M192b played: **48/48 cleared on both, 227 lives lost against 248** (ratio 0.915; paired bootstrap 95 % upper bound 0.996, just under the 1.00 bar), so it passes its preregistered bars, narrowly. **It is not established out of sample:** on the 24 games not used at the mid-way checkpoint the ratio is 0.941 (upper bound 1.054). Nearly all of the gain is one training lineage's, and on Hard Stage 6 gets worse (117 lives against 108). Evidence: [`m202_wg_dbonly_hard_20261225/`](research/rsi/evidence/m202_wg_dbonly_hard_20261225/), ledger `T-20261128-672`.
- **Still open:** M199 (releasing a held Bomb only in those spell cards, [`m199_phase_release_20261225/`](research/rsi/evidence/m199_phase_release_20261225/)), paused before its main panel was played.

## Historical Windows workbench (Phase 2)

**Historical status:** native game NOT built in this assistant environment, so real-game RL training has not occurred. See [EVIDENCE.md](EVIDENCE.md) and [STATE.md](STATE.md).

This update adds a PowerShell/WSL2 installer, pure PyTorch PPO, proper time-limit bootstrapping, mask-aware bullet observations, seeded evaluation, baseline planner, native spell discovery, reproducibility and replay scripts. All real-game work calls the native Taisei C API; there is no physics substitute.

---

# Native Touhou-style RL: Taisei integration (Phase 1)

**Project objective:** RL evaluation and training on the actual, open-source Taisei game logic, not a handmade physics approximation. Target: full bullet-hell difficulty, boss offense, native grazing, collision safety, and reproducible evaluation.

## Status (2026-10-18)

- Upstream source/API inspected: `touhourl/taisei-sim` (`src/sim/taisei_sim.h`, `sim.c`, `runtime.c`) and `taisei-project/taisei`.
- First Python `ctypes` wrapper and an optional Gymnasium adapter implemented, with ABI size validation against the native library when loaded.
- Four interface tests passed using a **stub native interface**; **these do not validate gameplay**.
- Engine **not compiled or executed in the current environment**: outbound GitHub DNS resolution blocked; source not mounted. No claim of native game fidelity or RL outcomes has yet been made.
- Old toy PPO models **cannot simply be transferred** to this new game's state/action representation; retraining required.

## Setup on GNU/Linux (or WSL2, dependencies may vary)

Upstream's `taisei-sim` README currently documents `git clone --recurse-submodules` and `make`. Current source requires Meson >=1.8, Python >=3.7, SDL3 and other dependencies. Consult upstream `doc/BUILD.rst` for the OS-specific dependencies. The upstream project supports GNU/Linux; Windows native builds are not assumed to work.

```bash
# 0. From this project's directory; have git, C compiler, meson, ninja, Python available.
python scripts/doctor.py --check-dns
bash scripts/build_taisei_game.sh
bash scripts/build_taisei_sim.sh

# 1. Locate compiled shared library
find upstream/taisei-sim/build -name 'libtaisei_sim.so*'

# 2. ACTUAL native smoke test — replace the path with the one printed above
python scripts/smoke_native.py \
  --library "$PWD/upstream/taisei-sim/build/src/sim/libtaisei_sim.so" \
  --stage 1 --difficulty 2 --frames 600

# 3. Optional PPO: real Taisei game, NOT the toy simulator
python -m pip install gymnasium numpy stable-baselines3
python scripts/train_sb3.py \
  --library "$PWD/upstream/taisei-sim/build/src/sim/libtaisei_sim.so" \
  --stage 1 --difficulty 2 --steps 100000
```

**Note:** library path shown is a plausible Meson layout, not a verified binary path; use `find` output. Runtime may need resource data path; pass `--resource-path` to the smoke test or use `TAISEI_RES_PATH`. Incompatible runtime dependencies must be resolved before proceeding. The provided build helper may need platform-specific changes; it's not yet validated on a successful Taisei build.

## What is implemented

- `native_rl/taisei_ffi.py`: native ABI v1 structures, functions, runtime size guards, exact game state, projectiles, lasers, seeded stage reset, native step, native replay export.
- `native_rl/env.py`: explicit Gym-style reset/step API; action mapping (18 combinations of directions+focus) with auto shooting; per-frame damage, deaths, grazing, win metrics; closest-approach projectile ranking and laser samples as observation features.
- `native_rl/gym_adapter.py`: optional Stable-Baselines3-compatible `gymnasium.Env` and flattened observations.
- `scripts/build_taisei_sim.sh`: build-helper for upstream native game logic; upstream's source is fetched separately, not copied into this bundle.
- `scripts/build_taisei_game.sh`: builds the original rendered Taisei game separately for fidelity and visualization.
- `scripts/doctor.py`: readiness audit of local dependencies and native-library load.
- `scripts/smoke_native.py`: fail-fast REAL Taisei episode verification, with frame-level native observations.
- `scripts/train_sb3.py`: optional SB3 PPO example for **authentic native simulation once compiled**. Not yet executed.
- `tests/test_native_interface.py`: tests only adapter logic and fail-fast behavior, not native physics.

## Integrity / milestone gates

1. **Game exists:** successful compilation, screenshots/replay demonstrating the official rendered Taisei engine. **NOT MET**.
2. **Native simulator works:** loads ABI, starts actual stage, observes projectiles, returns consistent frames and native statistics. **NOT MET**.
3. **Fidelity cross-check:** repeated input sequences with matched game mechanics against the rendered engine, including collision/graze. **NOT MET**.
4. **Baseline real-game controllers:** random, geometric planner, human/playback on identical genuine stages. **NOT MET**.
5. **RL on real-game engine:** train and evaluate in authentic stages; separately track deaths, boss damage and native graze; held-out stages/spells. **NOT MET**.

**Prototype-exit contract:** This Python wrapper is integration code, not the game, and it is only a useful interim deliverable. No RL experiment counts as a real-game result until gates 1–3 are met. We should not repeat the earlier failure of treating the prototype as the project's destination.

## Observations / limitations

- Our initial Stage 1 episode includes stage content before a boss, so boss damage can remain zero for a long time. Spell practice is the appropriate next target after enumerating stage IDs from the real game.
- `frames_per_action=1` prioritizes responsive dodging but reduces training throughput; benchmarking will guide possible frame skipping.
- States hold only the highest-risk 64 projectiles and 16 laser samples, while the full bullet/laser counts remain visible. Dense-pattern truncation and collision-risk priority should be studied as explicit observation ablations.
- Native graze count is used rather than the old custom graze counter. **Perfect dodge** as an extra research metric must be explicitly defined separately.
- Strong policy performance in the toy game is not evidence of actual Touhou competence.
- Raw C ABI depends on the upstream header; if the header changes, current code fails its size checks rather than trying to use mismatched structures.
- Upstream library documents only one active simulation per process; vectorized training would require multiprocessing, not many native instances in one process.
- Headless simulation may differ from a rendered/full game; fidelity requires experiments, not assumption.

## Primary external sources

- Native fork: https://github.com/touhourl/taisei-sim
- Original full game: https://github.com/taisei-project/taisei
- Upstream headless API: https://github.com/touhourl/taisei-sim/blob/master/src/sim/taisei_sim.h
- Building: https://github.com/taisei-project/taisei/blob/master/doc/BUILD.rst

