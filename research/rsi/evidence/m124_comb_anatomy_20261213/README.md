# M124 — Stage 6 death anatomy under the combined fork (lane B; diagnosis)

Brief: `claude/taisei-rsi-worker-brief-20261213-d.md` (lane B follow-up M124; supervisor dispatch Cycle 86).
No SUPPORTED / FALSIFIED claim; one measurement ledger event (task M124).

## Declaration (committed before any sample life loss is classified)

- Script: `research/rsi/m124_comb_anatomy.py` — a thin wrapper over the pinned, unchanged `m122_s6_anatomy.py`
  (sha256 bf6ebd05…). It rebinds the sample, the smoke episodes, the child's student / active fork
  (M121 ARM = LATE-107-COMBO + S30F with `tti_fork_comb` 6711c4e3…, Bomb channel forced 0), the reading list
  (+ "B ≥ 30 % → Bomb timing", appended last), task id / output dir / pins and `m122.__file__` (so M122's
  orchestration spawns this wrapper's children). Tests: `test_m124_comb_anatomy.py`.
- `declaration.json`: sample = M121 CP1 ARM S6E 146100–146107 × 48500 / 48600 / 48700 (24 spent val episodes,
  **70 life losses**, T on every one); no report sample (no M121 CP2 dev episode is used); smoke = M121 CP1 ARM S5E
  48500 / 146005 and 48700 / 146005 (outside the sample, first life loss only).
- Classes, precedence (B → N → T → U → E-sel → E-pass), T search (M57 best_of_safe over m25 continuation_policy /
  fork_jobs at k − 15; K_HOLD 8, H 120, H_PREFIX 60, alive_drop; continuations {v3-m3, M121 ARM stack with Bomb 0}),
  U (combined fork, played action, j0 = k − 5, TOL 2) and fidelity checks = M122's declaration @ 4957a0d3.
- Reading (first that holds, in order): T ≥ 40 % "S6 needs earlier positioning"; E-sel ≥ 40 % "shield escape
  selection"; U ≥ 30 % "perception still blind"; B ≥ 30 % "Bomb timing"; else "mixed".
- Declared worst case **927,241** decisions ≤ 1.5M (hard stop 2.0M).
- Disclosed: M122's child writes a fixed `'fork': 'fork2'` label into each per-episode output; it is not used by any
  rule. The active fork here is the combined fork (`declaration.json` `active_fork`).

## Plumbing smoke — PASS (`smoke/`)

M121 CP1 ARM S5E 48500 / 146005 and 48700 / 146005 (outside the sample): the recomputed M121 ARM stack (comb fork)
equals the committed shield row + executed action at **every** decision (6,182 + 6,176); T search ran (safe sets 10 / 8);
fork-vs-fresh fidelity **4/4** equal. 44,462 decisions (jobs 19,318 + fidelity 25,144).

## Result — reading **"perception still blind"** (`result.json`, `per_life_loss.jsonl.gz`, `primary/`, `jobs.json`)

Run 21:56–00:30 SGT, local 2 cores (Intel Xeon), single-threaded children (oracle_nothreads shim), library a9a07de8…
(build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim PASS), torch 2.9.1 CPU. 24/24 episodes rc 0, **0 skipped**;
the recomputed M121 ARM stack equals the committed shield row + executed action at **all 557,933 replayed decisions**.
`compute` → `recompute` reproduced.

**Primary M121 CP1 ARM (comb) S6E, 70 life losses (T on every one):**

| class | n | share (Wilson 95 %) | M122 under fork2 (75) |
|---|---|---|---|
| B (Bomb active / enemy or unidentified killer) | 15 | 21.4 % [13.4, 32.4] | 12 |
| N (T not evaluable) | 0 | 0 | 1 |
| **T (trapped at k − 15)** | **10** | 14.3 % [8.0, 24.3] | 0 |
| **U (combined fork blind for the played action at k − 5)** | **32** | **45.7 % [34.6, 57.3]** | 42 |
| E-sel | 10 | 14.3 % | 18 |
| E-pass | 3 | 4.3 % | 2 |

Rules: U ≥ 30 % holds → **"perception still blind"**; T ≥ 40 %, E-sel ≥ 40 %, B ≥ 30 % ("Bomb timing") do not hold.

Report only:
- **Killers:** linear projectiles 29, lasers 20, enemy bodies 8, unidentified 7, nonlinear projectiles 6. **NOCLEAR killers 3/70** (M122 fork2: 11/75); final-spell (phase 9) life losses 7 (M122: 18). The combined fork removed most final-spell NOCLEAR deaths.
- **U killers:** linear projectiles 21, lasers 7, nonlinear 4. The U linear killers are mostly **grazes**: their contact metric at death is 0.22–0.38 against the 0.25 threshold (one at 0.12), i.e. the fork's zero-margin hitbox just misses them.
- **T = 10, all in boss phase 11** (frames 22,149–25,168; 9 lasers, 1 projectile), all with **Bomb stock 0 at k − 15**, across all 3 lineages. These are new: under fork2 no death was trapped, and fork2 runs rarely reached this phase. Phase-11 deaths 11 (T 10, U 1).
- **B = 15**, none with a Bomb active at k: enemy-body killers 8, unidentified 7; 8 outside a boss fight, 5 in phase 8.
- Bomb stock at k − 15 over all 70: 0 → 40, 1 → 3, 2 → 6, 3 → 21. No committed Bomb step in k − 15..k for any life loss.
- Safe set at k − 15 (non-T): median 12/18. Witnesses teacher 388 / student 323. The arm's fork predicts the death at k − 5 for 7/70 (exact played-path fork 18/70); override in k − 5..k 35/70, fallback 23/70.
- Per lineage (B / T / U / E-sel / E-pass): 48500 4 / 3 / 12 / 3 / 1; 48600 3 / 5 / 11 / 3 / 1; 48700 8 / 2 / 9 / 4 / 1.

**Decisions: 828,734** (replay 557,933 + T continuation frames 226,339 + smoke 19,318 + fidelity 25,144) ≤ 1.5M
(declared worst case 927,241).
