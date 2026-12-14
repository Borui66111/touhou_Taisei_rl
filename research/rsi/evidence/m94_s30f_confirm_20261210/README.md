# M94 — S30F vs S30 confirmation on fresh seeds (lane A)

**Task:** brief `claude/taisei-rsi-worker-brief-20261210-e.md` rank 1 (supervisor Cycle 60), lane A; M95 follows in
the same session. **Driver:** `research/rsi/m94_s30f_confirm.py` — a thin wrapper around the pinned, byte-identical
`research/rsi/m93_shield_sweep.py` (sha256 `3e2b8383…4d56`); only a seed / arm configuration is set on the m93 module.
No shield-code change: `tti_shield_ext` 4690b012…, `tti_shield` 1ceaa6d4…, `m81_tti_shield` ac5913c9…,
`m85_combo_shield` 656c17a5…, `m56_normal_gate` 7cfff759… are checked in every episode child (M93's `pins.json`).
Tests `research/rsi/test_m94_s30f_confirm.py`. Decision-time only, no training.

## Preregistration (written before any M94 episode on 134000–134203; criteria verbatim from the brief)

**H94:** the least-bad fallback (S30F) raises COMBO Stage 1 Hard survival and clears over the M81 rule (S30) on unseen
seeds, without hurting Normal.

**Arms** (policy = M75 index-107 per lineage 48500 / 48600 / 48700, `m75_arm_of_<p>/cp3_model_phase107.pt`,
sha-gated against M75's SHA256SUMS; TSKILL3 v1, `torch_ppo.evaluate` deterministic argmax, wall mask on, skills
NONE, 20k cap, every episode under M56's difficulty observer, fail closed — exactly as M93):
- **S30** = `m81_tti_shield.ShieldGuard(h = 30)` unchanged (the M85 / M89 COMBO agent);
- **S30F** = `tti_shield_ext.shield_action_ext(h = 30, fallback = True)` via M93's `ExtGuard` (when no valid action is
  free of a predicted hit within 30, play the valid action with the latest predicted first hit, ties by logit then
  index).

**Seeds (lane A, scanned free before this preregistration — `checks/checks.json`):** Stage 1 **Hard 134000–134015**,
Stage 3 **Easy 134100–134115** (each × 3 lineages = 48 episodes per arm per stage), Stage 1 **Normal guard
134200–134203** (12 per arm). **Paired:** both arms play every seed. Pipeline check seed 134250 (Hard). Also scanned
and reserved for M95 (lane A, used only after M95's own preregistration): 134300–134307, 134350. No dev seed, no sealed
seed in M94.

**Values:** 20k value = 20,000 if cleared, else alive frames (clear = 20,000, QA-15). Any 10k-truncated report uses
`m87.value10` (frames ≥ 10,000 → 10,000, else alive frames; audit 17).

**Single checkpoint = final** (one `measurement` event "M94 final" + one result event):

| Verdict | Rule (S30F vs S30 on the same 48 Hard / 48 S3 Easy / 12 Normal episodes) |
|---|---|
| **SUPPORTED** | S30F Hard clears ≥ S30's **+ 6** (of 48) AND S30F Hard 20k mean ≥ **1.08 ×** S30's AND S30F Normal clears ≥ S30's − 1 AND Bombs 0 (all M94 episodes, both arms) AND S30F override rate ≤ 15 % of alive decisions (all its M94 episodes) |
| **FALSIFIED** | S30F Hard 20k mean < 1.00 × S30's OR S30F Hard clears ≤ S30's |
| INDETERMINATE | otherwise |

**Secondary (preregistered; decides the default shield only):** S30F becomes the default shield setting iff H94
SUPPORTED AND S30F S3 Easy 20k mean ≥ 1.00 × S30's. Otherwise S30 stays the default (and M95 runs with S30).

**Report:** per-lineage Hard / S3 means and clears; deaths by class (`m7.classify_fatal`; laser-proximate share);
fallback activations; stay share (freeze check); action-change and override rates; a paired sign count per seed
(S30F value20 higher / lower / tie; clears only-S30F / only-S30 / both); 10k-truncated means.

**If SUPPORTED** (brief): the supervisor (after the auditor) counts COMBO-S30F Stage 1 Hard dev 26/48, ΣD 96 (M93 CP2)
as the scoreboard entry, backed by M94. **Fallback:** FALSIFIED / INDETERMINATE → S30 stays; M95 runs with S30.

**Execution:** GitHub-hosted runners, one job per lineage with both arms in the same job (same CPU, recorded;
per-vendor F0′), pinned math env, collected with manifests (`m94_s30f_confirm.py collect --job-id <job>`). Per job:
Hard and S3 Easy interleaved per seed index with both arms side by side (Hard first = primary), Normal guard last.
**Budget:** ≤ 2.8M decisions expected (≈ 216 episodes × ~12k); hard stop **3.5M** = checks 0.1M + runs 3.4M
(3 jobs × 1,133,333, reserved per episode at 20,015 before it starts); 1 worker run; by 2026-12-12 18:00 SGT.

## Pre-registration checks (before the preregistration; no M94 val seed) — `checks/checks.json`: **all PASS**, 35,622 decisions

| Check | Result |
|---|---|
| m93 driver pin | `m93_shield_sweep.py` sha256 = 3e2b8383… (unchanged since M93's result commit 86a9ae8d); M93 pins (5 files) unchanged |
| Seed scan (18,673 evidence + fan-out files, 44,943 seed integers, ledger seed keys, used / forbidden ranges incl. M93's 133000–133299 and lane B 110000–129999) | 134000–134015, 134100–134115, 134200–134203, 134250, 134300–134307, 134350: **free**, all inside lane A 130000–139999 |
| Fixture (M85 committed shield rows) | 312/312: S30 = M81 = committed rows (M93's fixture check, unchanged) |
| Identity (M93's identity: M85 CP1 COMBO episode m75_arm_of_48600, S3 Easy 108000, Intel), re-simulated through the M94 wrapper | report (digest 15855146161172248544), trace and shield rows **identical**; 10,554 decisions |
| Pipeline 134250, Hard, lineage 48500 | S30: 12,223 decisions, not cleared, 3 deaths, 278 overrides; S30F: 12,845 decisions, **cleared**, 2 deaths, 336 overrides, 19 fallbacks; difficulty [3] throughout; guard rows consistent; Bombs 0; result files carry task M94 |
| Models | 48500 / 48600 / 48700 index-107 sha256 = M75 SHA256SUMS |
| `validate_rebuilt_sim` | PASS (smoke, determinism, demo_replay, teacher_e4, teacher_e2) — `checks/validate_rebuilt_sim.json` |

The single pipeline seed (one S30F clear vs one S30 game over) is a plumbing check only; it is not part of any
criterion and nothing was changed after it. Environment: library `a6ce7546…d4af` (build_rebuilt_sim.sh + shared SDL3
taisei-3.4.12), torch 2.9.1+cu128 CPU, Python 3.13, Intel Xeon @ 2.10 GHz (checks); runners record their own CPU.

## Result (single checkpoint = final) — **H94 INDETERMINATE**; default shield stays **S30**

Fan-out run **48494284119** (spec `m94-run-20261210` @ 44078fb3; one job per lineage, both arms per job, pinned math
env): 48500 Intel Xeon 6975P-C 37.5 min, 48600 Intel Xeon 6975P-C 35.9 min, 48700 Intel Xeon Platinum 8370C 61.4 min;
all rc 0, 0 episodes cut (216/216); runner outputs committed back (fcd5429c, 1623507c, b2629240) and collected with
`m94_s30f_confirm.py collect --job-id m94-run-20261210` (per-job SHA256SUMS checked) → `final/final.json`, episodes
under `final/{s1h,s3e,s1n}/<lineage>/<arm>/`. **2,644,648 decisions** (≤ 3.4M run hard stop). `recompute` →
final_reproduced true.

| Condition (preregistered) | S30 | S30F | Threshold | |
|---|---|---|---|---|
| Stage 1 Hard clears (48) | 16 | **21** (+5) | ≥ S30 + 6 = 22 | ✘ |
| Stage 1 Hard 20k mean (48) | 13,783.92 | **14,674.27** (1.0646 ×) | ≥ 1.08 × = 14,886.63 | ✘ |
| Normal guard clears (12) | 12 (4 deaths) | 12 (3 deaths) | ≥ S30 − 1 | ✔ |
| Bombs (all 216 episodes) | 0 | 0 | 0 | ✔ |
| S30F override rate (alive decisions) | 2.51 % | 2.68 % | ≤ 15 % | ✔ |
| Falsifiers: Hard mean < 1.00 × / Hard clears ≤ S30's | — | 1.0646 × / 21 > 16 | — | not falsified |

→ **INDETERMINATE** (two SUPPORTED conditions missed; neither falsifier hit). Secondary (default rule): needs H94
SUPPORTED → **S30 stays the default shield**; M95 runs with S30 (brief fallback).

Report only:
- Stage 3 Easy 20k mean S30F **13,788.10 vs 12,620.08 = 1.0926 ×**; S3 clears 12 vs 9 (48 each).
- Per lineage Hard clears / 20k mean: 48500 S30F 11 / 17,185.7 vs S30 10 / 16,450.4; 48600 1 / 11,546.0 vs
  1 / 11,573.2; 48700 9 / 15,291.1 vs 5 / 13,328.2. S3 Easy: 48500 6 / 15,021.1 vs 4 / 13,056.4; 48600 3 / 13,041.1 vs
  3 / 12,201.4; 48700 3 / 13,302.2 vs 2 / 12,602.4.
- Paired per seed (48 pairs): Hard S30F value20 higher 15 / lower 10 / tie 23; clears only-S30F 7, only-S30 2, both 14.
  S3 Easy higher 24 / lower 14 / tie 10; clears only-S30F 7, only-S30 4, both 5. Normal 12 ties (12 / 12 both).
- Deaths (fatal transitions) S30F 237 vs S30 257; laser-proximate share 0.211 vs 0.237; Hard fatal 106 vs 118
  (laser-proximate 44 vs 58); fallback activations 1,932 (S30F); stay share 0.698 vs 0.697 (no freeze); action-change
  rate 0.185 vs 0.185; 10k-truncated Hard 9,699.3 vs 9,684.2 and S3 9,787.6 vs 9,624.2 (the gain is late in the
  episode, as in M93).

**M94 total decisions 2,680,270** (checks 35,622 + runs 2,644,648) ≤ 2.8M expected, 3.5M hard stop; 1 worker run.
