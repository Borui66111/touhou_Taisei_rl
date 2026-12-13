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
