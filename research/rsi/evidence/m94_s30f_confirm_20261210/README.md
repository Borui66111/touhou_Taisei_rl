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
