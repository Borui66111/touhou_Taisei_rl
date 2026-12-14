# M121 — combined fork (fork2 fd2_m0 + laser telegraphs tele_r6) on Stages 5/6 (lane B, LONG run 1 of ≤ 2)

Brief: `claude/taisei-rsi-worker-brief-20261213-b.md`, lane B (supervisor Cycle 83). REF = M119's ARM (fork2 alone); ARM = the same stack with the S30F shield's per-action TTI = **min(fork2 fd2_m0, tele_r6)**.

## Step 0 declaration (committed BEFORE any step-0 metric, @ 7d290980)

- **New opt-in module `research/rsi/tti_fork_comb.py`** (sha 6711c4e3…): pure, observation-only combiner over the two pinned forks `tti_fork2.py` (3e2597d1…, member fd2_m0) and `tti_fork_tele.py` (93599bb2…, member tele_r6). Neither is edited. AST no-oracle test in `test_tti_fork_comb.py`.
- **Rule (brief, verbatim):** per movement action, the first-hit frame is the minimum of the two forks' first-hit frames (a "no hit" never wins over a hit), i.e. the union of both hazard sets.
- **Disclosed consequence of the verbatim rule:** tele_r6 = v1 + telegraphs, so the union also holds v1's constant-velocity projectile model next to fork2's fd2 model. Active lasers are identical in both forks.
- **No member selection** (members fixed by the brief). Step-0 script `research/rsi/m121_step0.py`; declaration `step0/declaration.json` (script + module sha256s, samples, costs).
- **GUARD sample:** M119's / M120's guard (M100 s3e 125000–125003 + M98 s1h 135000–135003, M75-107 BOMB, × 3 lineages = 24 episodes; every alive decision).
- **DEATHS sample (report only):** the union of M119's step-0 deaths (M118 class B or C, 104) and M120's (laser A or C, 64) in M118's S5+S6 sample: **144 deaths** (24 in both sets) in 48 episodes.
- **Gate (brief):** combined new-alarm rate (hit within 30 for the played action where v1 has none) **≤ 2.5 %**, else M121 FALSIFIED at step 0. Coverage at k−5 is report only.
- **Budget:** declared exact cost 1,060,386 decisions (line 1.2M).
- **Plumbing smoke** (outside every sample; `smoke/`): M115 CP1 LATE 48500 s6e 141102 (deaths at k = 933 / 2268) and M98 s1h 48500 135004 (guard path): 14,317 decisions, every fidelity check passed.

## Step 0 result — PASS (`step0/selection.json`, `step0/deaths.json`, `step0/child/`)

All 72 episodes re-simulated, **0 skipped** (every v1-vs-observation and v1-vs-logged-row fidelity check passed); 1,060,362 decisions.

| member | new-alarm rate (315,921 alive guard decisions) | S1H | S3E | coverage k−5: M119 set (104) | M120 set (64) | union (144) | union S5 | union S6 | union k−10 |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0 | 0 | 0 | 0.058 | 0.016 | 0.042 | 0.066 | 0.015 | 0.021 |
| fork2 fd2_m0 (REF) | 1.18 % | 0.37 % | 1.87 % | 0.442 | 0.078 | 0.326 | 0.303 | 0.353 | 0.271 |
| tele_r6 | 0.93 % | 1.48 % | 0.46 % | 0.058 | 0.578 | 0.292 | 0.263 | 0.324 | 0.250 |
| **comb (ARM)** | **2.11 %** | 1.86 % | 2.33 % | **0.442** | **0.641** | **0.576** | 0.500 | 0.662 | 0.500 |

- **Gate PASS:** 2.11 % ≤ 2.5 %. Comb's alarms beyond fork2's: 2,977 (0.94 % of alive guard decisions).
- **Consistency:** fork2 and tele_r6 reproduce M119's (0.442 / 1.18 %) and M120's (0.578 / 0.93 %) step-0 numbers exactly.
- **Comb ≥ max(component) on every death and offset** (checked).
- Union coverage by M118 class: A 0.925, B 0.313, C 0.466; by killer: laser 0.646, projectile 0.519; per lineage 48500 0.54, 48600 0.61, 48700 0.58.
- Reading: the two forks are close to complementary on S5/S6 deaths (fork2 sees the projectile killers, tele the class-A lasers); the price is about twice the alarm rate of either alone.

## Checks — PASS (`checks/checks.json`; 179,331 decisions, local, pinned math env ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41)

- Pins (m115 6ac5d535, m112 4f580ac7, m119 driver 2fd81dbf, m120 driver 3c68a085, tti_fork2 3e2597d1, tti_fork_tele 93599bb2, tti_fork_comb 6711c4e3, shield / oracle / M98 prefixes) and model gates OK.
- **Seed block 146000–146999 free.** One ledger text hit was excused by an exact, declared exception: T-20261128-223 `metrics.tpoc_alive` = 146285 (M73 CP1 alive-frame count, not a seed; `TEXT_NOT_SEED` in the driver, tested). No seed of M121 is 146285.
- **REF identity exact** (every field + the fork2 record) against the committed M119 CP1 ARM 48600 episodes S5E 139000 (cleared), S6E 139100, S3N 139200 (cleared). These are re-runs of committed lane-A episodes, named in the brief; outputs only under this directory.
- **F2CHK** (the ARM wrapper with telegraphs off) equals the committed M119 S5E 139000 episode on every field; its guard never differs from fork2's.
- **ARM pipeline checks** (48600; seeds 146990 / 146991 / 146992): comb record + 10-step sync checks, stage / difficulty, learned check all ok.
  - S5E cleared, genuine (17,743 frames; Bombs rule 2 + learned 2 confirmed).
  - S6E 19,819 frames, 3 deaths (rule 3 confirmed).
  - S3N cleared, genuine (16,677 frames; rule 3 + learned 1). On S3N the combined guard differed from fork2's on 265 of 16,677 decisions; overrides 954 vs fork2's 739 on the same states.
- **Replays digest-equal 3/3.**
- Driver: `research/rsi/m121_combined_fork.py`, a thin wrapper over pinned m115 → m112 and the pinned M119 driver (its `install_fork2` is the REF arm).

## Preregistration

T-20261128-403 (criteria = brief 2026-12-13-b, verbatim in substance; see the driver docstring). Budget so far: step 0 1,060,362 + smoke 14,317 + checks 179,331 = **1,254,010** decisions. `SHA256SUMS.prereg` = this directory at the preregistration commit.

## CP1 — PASS_UNAMBIGUOUS → self-continue to CP2 (`cp1.json`, `cp1/`; fan-out run 49087724914)

Spec m121-cp1-20261213 @ d2297164. Runners: 48500 AMD EPYC 9V74 133.0 min, 48600 AMD EPYC 9V74 113.8 min, 48700 Intel Xeon 6975P-C 101.8 min; 144/144 rc 0, nothing cut; **2,489,651 decisions**. `recompute --cp cp1` reproduced.

| stage (val, 24 eps / arm) | REF fork2 mean | ARM comb mean | ARM/REF | threshold (pass / unambiguous) | genuine clears REF / ARM |
|---|---|---|---|---|---|
| S6 Easy 30k | 18,667.79 | 23,466.25 | **1.257** | ≥ 1.05 / ≥ 1.10 ✔ | 0 / 0 |
| S5 Easy 30k | 19,946.42 | 23,013.17 | **1.154** | ≥ 0.97 / ≥ 1.00 ✔ | 9 / 14 |
| S3 Normal 20k | 16,821.21 | 18,781.79 | **1.117** | ≥ 0.97 / ≥ 1.00 ✔ | 16 / 21 |

All 60 reported clears are genuine. Pooled S5E+S6E val ratio 1.204.

Per lineage (REF → ARM mean value):

| lineage | S5E | S6E | S3N |
|---|---|---|---|
| 48500 | 20,716 → 26,649 | 20,513 → 26,543 | 19,328 → 18,624 |
| 48600 | 18,475 → 19,576 | 16,212 → 24,246 | 14,570 → 17,722 |
| 48700 | 20,648 → 22,814 | 19,279 → 19,610 | 16,566 → 20,000 |

Report only (ARM vs REF):
- Override rate: S5E 7.9 vs 4.9 %, S6E 9.6 vs 6.2 %, S3N 4.8 vs 3.9 % (no stage > 15 %). Guard action ≠ fork2 guard on the same states: 2.7 / 3.0 / 1.5 % of decisions; a telegraph was visible on 5.6 / 4.8 / 2.1 %.
- Confirmed Bombs by source (rule / learned / both): S6E 125 / 11 / 0 vs 22 / 61 / 0; S5E 79 / 39 / 10 vs 33 / 42 / 6; S3N 25 / 69 / 5 vs 13 / 78 / 0. As in M120, the combined fork moves S6 Bombs to the M98 rule.
- S6E life losses 70 vs 71; with an override in the prior 30 decisions 50 vs 46. Stock empty at death: S6E 40/70 vs 18/71. At boss phase 9 (final spell): 7 (stock empty 1) vs 8 (3). S6E episodes alive at the 30k cap: 3 vs 1; no S6 clear in either arm.

## CP2 launch

- **REF identity gate PASS** (`cp2_identity/identity.json`; 44,986 decisions, local Intel Xeon, pinned math env): REF m121_f2_of_48600 on dev 42152 × S5E / S6E / S3N equals the committed M119 CP2 fork2 dev files (`fanout/results/m119-cp2-20261212/cp2-48600`, manifest checked) on every field, including trace, shield rows, Bomb / learned / m97obs / stage records and the fork2 record.
- **`cp2-launch` ok:** used so far 3,743,661 (step 0 1,060,362 + smoke 14,317 + checks 179,331 + CP1 2,489,651); per-job stop = min(1,280,720, (7.2M − 3,743,661 − 160,090) // 3) = **1,098,749**; projections 2 × ARM CP1 × 1.05 = 1,002,439 / 888,493 / 879,732 ≤ stop.
- Projected M121 total ≈ 6.5M (≈ 8 % over the 6.0M soft budget, under the 7.2M hard stop; the preregistered launch rule binds).
- Spec m121-cp2-20261213: ARM only, dev 42152–42167 × 3 lineages, 144 episodes.

## CP2 — dev, ARM only → **H121 SUPPORTED** (`cp2.json`, `cp2/`; fan-out run 49103810837; collected in worker run 2)

Runners: cp2-48500 Intel Xeon 6975P-C 141 min, cp2-48600 AMD EPYC 9V45 116 min, cp2-48700 Intel Xeon 6973P-C 135 min; 144/144 rc 0, nothing cut, manifests checked; **2,614,318 decisions**. REF = the committed M119 CP2 fork2 dev files (identity gated above). `collect --cp cp2` then `recompute --cp cp2` → reproduced.

| stage (dev 42152–42167 × 3, 48 eps) | REF fork2 mean | ARM comb mean | ARM/REF | criterion | genuine clears REF / ARM |
|---|---|---|---|---|---|
| S6 Easy 30k | 19,601.02 | 22,992.40 | **1.173** | ≥ 1.05 ✔ | 0 / **2** |
| S5 Easy 30k | 20,349.75 | 21,396.00 | 1.051 | — | 17 / **22** (≥ 14 ✔) |
| S3 Normal 20k | 17,861.31 | 18,284.54 | **1.024** | ≥ 0.97 ✔ | 35 / 38 |
| pooled S5E+S6E | | | **1.111** | ≥ 1.02 ✔ | |

All 62 reported ARM clears are genuine ✔ → **SUPPORTED**. FALSIFIED conditions (S6E < 1.00 or pooled < 0.98) do not hold.

- **First genuine Stage 6 Easy clears of the project (report; not the separate capability claim):** ARM 48600 / 42164 (29,675 frames) and 48600 / 42165 (29,998 frames). 2/48 < 3/48, so **s6_first_capability = false** as preregistered. The lowest-seed S6E clear (42164 / 48600) replays open-loop **digest-equal** (29,675 steps, 8 Bombs, won).
- Replays (lowest-seed ARM dev clears, fresh process): S5E 42152 / 48500 (16,203 steps) and S3N 42152 / 48500 (15,468) digest-equal; **61,346** replay decisions.
- Per lineage ARM/REF: S6E 48500 1.241, 48600 1.242, 48700 1.038; S5E 0.950 / 1.039 / 1.206; S3N 1.030 / 1.170 / 0.896.
- Report: S6E ARM alive at the 30k cap 3 episodes. Confirmed Bombs (rule / learned / both): S6E 236 / 29 / 0, S5E 143 / 79 / 28, S3N 53 / 135 / 1. S6E life losses 141 vs REF 150; stock empty at death 75 vs 29; at final-spell phase 9: 27 vs 36.

**M121 decisions: 6,464,311** (run 1 3,788,647 + CP2 2,614,318 + replays 61,346) ≤ 7.2M hard stop; 7.7 % over the 6.0M soft budget (accepted by the supervisor, Cycle 86).
