# M101 — Stage 3 Normal first-capability probe (lane B, COMBO S30, no Bombs, no training)

Brief `claude/taisei-rsi-worker-brief-20261211.md`, task M101 (rank 3, lane B, first in the lane-B session).
Dispatched by the supervisor (Cycle 63, 2026-12-11 ~12:10 SGT). Driver `research/rsi/m101_s3_normal_probe.py`, tests
`research/rsi/test_m101_s3_normal_probe.py`.

## Preregistration (written before any M101 counted episode)

**H101 (brief, verbatim):** COMBO (M75 index-107 per lineage, sha-gated, + **S30**, no Bombs) clears Stage 3 on Normal
(difficulty 2) — a first capability on a new difficulty of Stage 3.

**Design (no new episode code).**
- **COMBO episodes** = `m97_s3_clear_confirm.py` `episode` child (sha256 `dfb0df97…` pinned; audited in auditor run 19):
  M93's pinned episode child (`m93_shield_sweep.py` `3e2b8383…`, its pins and `pins.json` in force) with arm `s30` =
  `m81_tti_shield.ShieldGuard(h* = 30)` unchanged, deterministic argmax, wall mask on, skills NONE (no Bombs), TSKILL3
  v1, M56 difficulty observer fail-closed, and M97's read-only native observer underneath. Only module constants are
  rebound: task / prereg mark / out dir / child path, the **difficulty constant `m97.EASY` → 2 (Normal)**, the seed
  lists and the seed gate.
- **Genuine clear** = M97's `genuine_clear`, unchanged: report cleared AND native final `episode_status` WON (2) AND
  `stage_clear` ≠ 0 AND `game_over` 0 AND frames < 20,000 AND `practice_mode` 0 AND `continues_used` 0 AND
  `bombs_used` 0 (native and report) AND difficulty values `[2]` at reset and every pre-step state (its check key is
  named `difficulty_easy` in M97; with the rebound constant it tests `[2]`) AND stock config. Every reported clear is
  checked.
- **NONE episodes (report-only reference, needed for the FALSIFIED rule)** = `m89_hard_probe.py` `episode` child
  (sha256 `8235d43c…` pinned): the same M75 index-107 policy alone (no shield), M56 observer fail-closed, with its stage
  / difficulty constants rebound to Stage 3 / Normal and M97's observer underneath. Never on dev seeds.
- **Replay** = `m97_s3_clear_confirm.py` `replay` (open-loop native re-simulation in a fresh process, executed
  movement actions, skill 0; pass = final digest, frames, steps, deaths and won equal).
- **Models:** `evidence/m75_scale_ppo_20261209/m75_arm_of_<p>/cp3_model_phase107.pt`, sha256-gated against M75's
  `SHA256SUMS`.
- Stage 3, Normal (2), Reimu A, deterministic, 20k cap; value20 = 20,000 if cleared else alive frames (QA-15).

**Seeds (lane B).** Block 125500–125599 scanned in step 0 (free). CP1 val **125500–125507** × lineages 48500 / 48600 /
48700 (24 COMBO + 24 NONE); pipeline **125590** (step 0, not counted); CP2 dev **42152–42167** × 3 lineages, COMBO
only (48). No sealed seed, no lane-A seed.

**Checkpoints and criteria (brief verbatim; readings fixed here).**
- **CP1 pass** iff ≥ 1/24 genuine COMBO clears AND Bombs 0 (24 COMBO episodes; native `bombs_used` + report).
  **Unambiguous** (self-continue into CP2 in this session, G7 2a; brief header: ≥ 1 count above the bar) iff ≥ 2/24
  genuine clears AND Bombs 0. A 1/24 pass is borderline: stop, commit, wake the supervisor; CP2 then needs its
  decision (the CP2 gate in code opens only on a succeeded CP1 measurement with `cp1_pass` and `cp1_unambiguous` true).
- **CP2** (dev, COMBO only, 48 episodes): **SUPPORTED** iff dev ≥ 3/48 genuine clears AND the lowest-seed genuine dev
  clear (ties: lowest lineage) replays digest-equal.
- **FALSIFIED** iff CP1 0/24 genuine AND COMBO CP1 20k mean < 1.20 × NONE CP1 20k mean.
- **Else INDETERMINATE** (incl. a CP1 FAIL with COMBO ≥ 1.20 × NONE, a CP1 FAIL on Bombs, and a CP2 below 3/48 or
  without a digest-equal replay).
- **Report (no criterion):** clears / deaths per lineage, 20k mean, death times (decision index k of every
  alive→dead transition), boss reached (M56 rows), laser-proximate fatal share (`m7.classify_fatal`), override rate,
  unexplained-invulnerable frames.

**Budget.** ≤ 1.5M expected (~1.0M), hard stop 1.8M: step 0 ≤ 80,000 (used 20,297); CP1 runners 3 jobs × 330,000
(16 × 20,015 = 320,240; COMBO first, NONE after); CP2 runners 3 jobs × 330,000, launched only if decisions so far
+ 990,000 + 25,000 (replay) ≤ 1,800,000. Runners: spec `m101-cp1-20261211` (one job per lineage), then
`m101-cp2-20261211`. Runner CPUs cannot be chosen; CPU recorded per job; the replay is CPU-independent.

## Step 0 (before this preregistration; PASS, 20,297 decisions, local 2 cores)

`m101_s3_normal_probe.py step0` → `step0/step0.json`:
- **Normal accepted and reported:** COMBO (48500, S30) and NONE (48500) on pipeline seed 125590, Stage 3 Normal:
  difficulty values `[2]` at reset and every pre-step state (M56 observer, fail-closed), M97 observer final
  `difficulty` 2, `stage_id` 3, practice 0, continues 0, `bombs_used` 0, stock config. Pipeline only (not counted,
  disclosed): COMBO game over at 5,474 frames (3 deaths, 177 overrides, guard rows consistent), NONE game over at
  4,241 frames.
- **Identity:** the M93 S30 identity episode (M85 CP1 COMBO, `m75_arm_of_48600`, Stage 3 Easy 108000) through this
  binding (M97 child + M97 observer) reproduces the committed report, trace and shield rows exactly (10,554 decisions,
  digest 15855146161172248544).
- **Seed scan** 125500–125599: free (21,431 files, 47,411 seed-keyed integers, ledger seed keys and 6-digit text: no
  hit; no used-range overlap).
- Models 3/3 match M75's `SHA256SUMS`; pins OK.
- Environment: local library `7144bfd5…` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim
  smoke / determinism / demo_replay PASS), torch 2.9.1+cu128 CPU, Python 3.13.18, Intel Xeon @ 2.10 GHz.

## CP1 result (runners; `cp1.json`, collected with manifests) — CP1 FAIL (0/24) → **H101 INDETERMINATE (final)**

Spec `m101-cp1-20261211` → fan-out run **48713559708** (cp1-48500 / 48600 / 48700: all Intel Xeon 6975P-C, 5.3 /
6.0 / 5.9 min, rc 0; 48/48 episodes, nothing cut). `m101_s3_normal_probe.py recompute` → `cp1_reproduced` true.

| Stage 3 Normal, val 125500–125507 × 3 | COMBO (S30) | NONE (policy alone) |
|---|---|---|
| genuine clears (reported) | **0/24** (0) | 0/24 (0) |
| deaths | 72 (every episode a game over) | 72 |
| mean 20k value | **6,013.58** (48500 4,898.38 / 48600 6,152.00 / 48700 6,990.38) | **4,248.00** (4,377.25 / 4,310.63 / 4,056.13) |
| Bombs (report + native) | 0 | 0 |

- **CP1 rule:** ≥ 1/24 genuine COMBO clears AND Bombs 0 → **FAIL** (0/24). No CP2, no dev episode.
- **FALSIFIED rule:** CP1 0/24 AND COMBO mean < 1.20 × NONE → COMBO / NONE = 72163/50976 = **1.416 ≥ 1.20** → not
  FALSIFIED → **INDETERMINATE** (as preregistered).
- **Report:** COMBO death times (decision index k of alive→dead transitions, 72 deaths): quartiles 2,132 / 5,100 /
  5,584, max 13,860; the last death of 20/24 episodes falls in k 4,140–6,257, 4 episodes reached k 9,945–13,860; NONE
  median death k 3,333, max 5,945. M56 boss-active rows start at decision 2,699 in every COMBO episode (the same
  decision as on Easy, i.e. the Stage 3 mid-stage boss); 23/24 COMBO non-clears reached it (max phase index 3 in 20, 2
  in 3); NONE 22/24. Laser-proximate fatal share COMBO 1/72, NONE 0/72 (Stage 3 Normal deaths here are bullet deaths).
  Shield override rate 2.49 % of alive decisions (3,591 / 144,350). Unexplained-invulnerable frames 0 everywhere.
  Reading: the shield lifts survival by 1.42× over the policy alone, but on Normal COMBO dies mostly around the
  mid-stage boss (≈ k 5,100–5,800), far short of the ~17k frames an Easy clear takes.
- **Decisions:** step 0 20,297 + CP1 255,878 = **276,175** (≤ 1.5M).
