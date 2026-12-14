# M95 — Stage 1 Lunatic first-capability probe (lane A)

**Task:** brief `claude/taisei-rsi-worker-brief-20261210-e.md` rank 2 (supervisor Cycle 60; unchanged by brief -f),
lane A, same session after M94. **Driver:** `research/rsi/m95_lunatic_probe.py` — a thin wrapper that sets a seed /
difficulty configuration on pinned, unchanged drivers: COMBO episodes = `m93_shield_sweep.cmd_episode` (sha256
3e2b8383…), NONE episodes and the v4 / v3-m3 teacher = `m89_hard_probe` (sha256 8235d43c…; `m65_teacher_v4.py`
93ccb7d1… pinned by m89) with its difficulty constant set to Lunatic. No new episode code, no shield-code change
(`tti_shield` 1ceaa6d4…, `m81_tti_shield` ac5913c9…, `tti_shield_ext` 4690b012…, `m56_normal_gate` 7cfff759… are
checked in every child). Tests `research/rsi/test_m95_lunatic_probe.py`. No training.

## Preregistration (written after M94's result and before any M95 CP1 / CP2 episode; criteria verbatim from the brief)

**H95:** COMBO (M75 index-107 + the shield default after M94) clears Stage 1 **Lunatic** on some seeds — a first-ever
capability (G2 "new difficulty" milestone if verified).

**Shield:** **S30** = `m81_tti_shield.ShieldGuard(h = 30)` (the M85 / M89 COMBO shield). Reason: M94's result event
T-20261128-301 is **INDETERMINATE**, and its preregistered secondary rule makes S30F the default only if H94 is
SUPPORTED → S30 stays the default (brief: "shield = S30F if M94 made it default, else S30").

**Agent:** M75 `m75_arm_of_<p>/cp3_model_phase107.pt` per lineage 48500 / 48600 / 48700 (sha-gated against M75's
SHA256SUMS), `torch_ppo.evaluate` deterministic argmax, wall mask on, skills NONE (Bombs 0), TSKILL3 v1, Stage 1,
difficulty **Lunatic (4)**, Reimu A, 20k cap, every episode under M56's difficulty observer (fails closed if the
simulator reports anything but 4 at reset or at any pre-step state). 20k value = 20,000 if cleared, else alive frames.

| CP | Seeds / episodes | Pass |
|---|---|---|
| 1 (val) | **134300–134307** × 3 lineages = **24 COMBO** episodes; references on the same seeds, **report-only**: the policy alone (NONE, 24) and teacher **v4** (8; base planner v3-m3 + oracle hit-backtracking, ceiling 100,000 decisions incl. its from-scratch replay check) | COMBO ≥ **1/24** clears AND Bombs 0 (all COMBO CP1 episodes) → CP2. **0/24 → stop**: report mean 20k value, death times / classes, teacher result; **INDETERMINATE** (no capability yet). |
| 2 (dev) | **42152–42167** × 3 lineages = 48, COMBO only | **SUPPORTED** iff ≥ **3/48** dev clears AND Bombs 0. **FALSIFIED** iff 0/48. Else INDETERMINATE. |

CP1 is a single preregistered threshold (≥ 1 clear); a pass is self-continued to CP2 in this session (≥ 1 count over
the 0/24 stop line, Bombs 0). **Report:** clears, deaths, mean 20k value, laser-proximate share (`m7.classify_fatal`),
override rate, per-lineage clears; CP1 also NONE and v4 results.

**Order and execution:** local (2 cores; one native Taisei init per process). CP1: the 24 COMBO episodes first, then
the 24 NONE episodes, then the 8 v4 episodes (each reserved at its 100,000 ceiling and **cut first** if it would not fit
the CP1 line). CP2 only after the CP1 measurement event (status succeeded, `cp1_pass` true) is committed; the COMBO
child refuses dev seeds otherwise, and NONE never runs on dev.

**Budget:** expected ≈ 1.3M (step 0 0.075M + CP1 ≈ 0.6M + CP2 ≈ 0.63M) ≤ 1.5M; **hard stop 2.0M** = step 0 0.3M +
CP1 1.0M + CP2 0.7M (per-episode reservation 20,015; v4 100,000); 1 worker run; by 2026-12-12 18:00 SGT.

## Step 0 (fail closed; done while M94's runners worked, before this preregistration) — `step0/step0.json`: **PASS**, 74,699 decisions

| Check | Result |
|---|---|
| Lunatic accepted | `EnvConfig(difficulty=4)` resets; the simulator reports difficulty **4** at reset and at every pre-step state (M56 observer) for COMBO S30, COMBO S30F and NONE on check seed **134350** (lineage 48500) |
| Pipeline episodes 134350 (report only, not a criterion) | COMBO S30: 11,681 frames, 3 deaths, game over, 450 overrides; COMBO S30F: **cleared**, 2 deaths, 623 overrides, 17 fallbacks; NONE: 3,334 frames, 3 deaths (bullet-only); Bombs 0 |
| Teachers on Lunatic (134350) | v3-m3 (base only): 6,092 decisions, 3 deaths, replay check pass, difficulty [4]; v4 (ceiling 100k): 5,297 decisions, 3 deaths, 3 backtracks, search stopped by its budget, charged 28,942, replay pass, difficulty [4] |
| Seed scan | 134300–134307 and 134350 free (18,682 evidence + fan-out files; ledger seed keys except M94's prereg, which reserved them for M95; used ranges incl. M93's 133000–133299 and M94's 134000–134299) |
| Models / pins | 48500 / 48600 / 48700 index-107 sha256 = M75 SHA256SUMS; m93 / m89 drivers and all pins unchanged |

Disclosed: the pipeline seed 134350 was played by both S30 and S30F before the shield was fixed; it is a plumbing
check only (one seed), the shield choice follows M94's preregistered rule, and 134350 is not part of any criterion. The
driver changed after step 0 only by writing `SHIELD = 's30'` (step 0's check mode accepts either arm).
Environment: library `a6ce7546…d4af` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim PASS in
M94's checks), shim `a8e7beee…` (oracle_nothreads.c), torch 2.9.1+cu128 CPU, Python 3.13, Intel Xeon @ 2.10 GHz.

## CP1 result (val 134300–134307, Stage 1 Lunatic 20k) — **FAIL (0/24) → stop; H95 INDETERMINATE (final, as preregistered)**

Local run 16:40–17:15 SGT (2 cores, Intel Xeon @ 2.10 GHz), 56/56 jobs rc 0, nothing cut → `cp1/cp1.json`
(`m95_lunatic_probe.py recompute` reproduces it), report-only `cp1/death_times.json`. **696,539 decisions** (≤ 1.0M CP1 line).

| Agent (24 episodes unless noted) | Clears | Deaths | Mean 20k value | Other |
|---|---|---|---|---|
| **COMBO = M75 index-107 + S30** | **0/24** | 72 (every episode a game over) | **9,698.79** (48500 11,256.25 / 48600 8,684.38 / 48700 9,155.75) | Bombs 0; override 3.47 % of alive decisions; laser-proximate fatal share 0.278 |
| NONE (policy alone; report) | 0/24 | 72 | 4,629.38 | Bombs 0; laser-proximate share 0.000 |
| v4 teacher (8 seeds; report) | 0/8 | 24 | 6,743.5 (alive 5,101–10,099) | 2–7 backtracks each, search stopped by its 100k budget in all 8; replay checks 8/8 pass, difficulty [4] |

CP1 rule: COMBO ≥ 1/24 clears AND Bombs 0 → **0/24 → FAIL → stop** (no CP2, no dev episode). Per the brief, a 0/24 CP1
is **INDETERMINATE** (no capability yet).

Report (death times, `cp1/death_times.json`; k = decision index of each death): COMBO deaths at k < 4,000: 19,
4,000–9,999: 26, ≥ 10,000: 27; **14/24 COMBO episodes reached k ≥ 11,000** (Stage 1 ends ≈ 13,200; the longest game
over at 12,275), so most COMBO games end in the late stage / boss section. NONE: 50 of 72 deaths before k = 4,000, none
reached 10,000. The shield roughly doubles Lunatic survival (9,698.79 vs 4,629.38) but does not convert it into clears
on these seeds. (Step 0's single S30F clear on 134350 remains a plumbing observation only.)

**M95 total decisions 771,238** (step 0 74,699 + CP1 696,539) ≤ 1.5M; 1 worker run.
