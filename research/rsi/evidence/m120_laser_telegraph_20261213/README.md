# M120 — laser telegraphs as fork hazards on Stages 5/6 (lane B, LONG run 1 of ≤ 2)

Brief: `claude/taisei-rsi-worker-brief-20261213.md` (supervisor Cycle 82). The M120 text is brief 20261212-f "M120" verbatim, plus one Cycle-82 report-only addition (held-out coverage).

## Step 0 declaration (committed BEFORE any step-0 metric)

- **New opt-in module `research/rsi/tti_fork_tele.py`.** It is pure and observation-only, with an AST no-oracle test in `test_tti_fork_tele.py`. No pinned file is edited, and lane A's `tti_fork2.py` is not used.
- **What it computes:** v1 unchanged, plus the visible telegraph of every not-yet-active laser as a hazard.
- **Activation rule, from Taisei's `laser_charge` at the locked upstream commit:**
  - The charge delay and target width are task arguments and are not exported, so **no warm-up timer is observable**.
  - Per the brief, the telegraph is therefore treated as a hazard over the whole horizon.
  - The hazard only lasts while `age + t < death_time − 12`, the laser's remaining active life.
  - A laser counts as a telegraph only while `age < death_time − 20` (not yet discharging; this also excludes cleared lasers).
- **Contact rule:** the player is within capsule radius R of a segment, or the player's per-frame motion line crosses the segment (Taisei's anti-phasing rule).
- **Family:** R ∈ {2, 4, 6} px (members `tele_r2`, `tele_r4`, `tele_r6`).
- **Step-0 script:** `research/rsi/m120_step0_select.py`. Its declaration is `step0/declaration.json`, with the script and module sha256s.
- **DEATHS sample:** the M118 S5+S6 laser life losses of primary class A or C: **64 deaths** (S5 A 17 + C 21, S6 A 23 + C 3) in 39 episodes.
- **GUARD sample:** M119's guard (M100 s3e + M98 s1h, 24 episodes, 318,976 decisions).
- **HELD-OUT sample (report only):** M115 CP1 LATE s5e 141002–141003 and s6e 141102–141103 × 3 lineages = 12 episodes. Their deaths are classified with M118's pure functions.
- **Metrics:** coverage at k−5 (held played action, hit within 30), and the guard new-alarm rate.
- **Selection rule:** among members with rate ≤ 2.0 %, the highest coverage wins; ties go to the lower rate, then the smaller R.
- **Gate:** selected coverage ≥ 0.30, else M120 is FALSIFIED at step 0.
- **Budget:** DEATHS + GUARD = 736,621 decisions (line 1.2M); HELD-OUT = 188,381 (line 0.4M).
- **Plumbing smoke** (outside every sample; plumbing only, no member compared): `smoke/`, M115 CP1 LATE 48500 s6e 141104, 19,872 decisions, all v1 checks passed.
- Note: M119's plumbing smoke (fork2) used M115 CP1 LATE 48600 s5e 141002, one of the held-out episodes here. No M120 metric was computed on it before this declaration.

## Step 0 result — PASS (`step0/selection.json`, `step0/deaths.json`, `step0/child/`)

All 75 episodes re-simulated with **0 skipped** (every v1-vs-observation and v1-vs-logged-row fidelity check passed). DEATHS + GUARD took 736,597 decisions; HELD-OUT took 188,381.

| member | coverage k−5 (64 laser A/C deaths) | new-alarm rate (315,921 alive guard decisions) | k−10 | class A (40) | class C (24) | S5 (38) | S6 (26) | held-out laser A/C (16) |
|---|---|---|---|---|---|---|---|---|
| v1 | 0.016 | 0 | 0.000 | 0.00 | 0.04 | 0.03 | 0.00 | 0.00 |
| tele_r2 | 0.531 | 0.75 % | 0.469 | 0.83 | 0.04 | 0.34 | 0.81 | 0.75 |
| tele_r4 | 0.563 | 0.84 % | 0.516 | 0.88 | 0.04 | 0.39 | 0.81 | 0.75 |
| **tele_r6** | **0.578** | **0.93 %** | 0.516 | 0.90 | 0.04 | 0.42 | 0.81 | 0.75 |

- **Selected: tele_r6.** All three members are eligible (rate ≤ 2.0 %), and tele_r6 has the highest coverage. The gate (≥ 0.30) passes.
- **Guard rates per stage (tele_r6):** S1H 1.48 %, S3E 0.46 %.
- **Coverage per lineage:** 48500 0.40, 48600 0.67, 48700 0.71.
- **Held-out sample:** 39 life losses, of which 16 are laser A/C (S5 A 9 + C 2, S6 A 4 + C 1). Coverage 12/16 for every member, 0/16 for v1.
- **Reading:** the telegraph fork sees almost all class-A laser deaths (0.90; S6 0.81). It does not help class-C lasers (lasers that were already active and moving): 0.04, the same as v1. That is expected: it only adds inactive lasers.

## Checks — PASS (`checks/checks.json`; 182,973 decisions, local, pinned math env)

- Pins and model gates OK. Seed block 145000–145999 is free.
- **REF identity is exact** against the committed M115 CP1 LATE 48600 episodes S5E 141000, S6E 141100 and S3N 141200, on every field.
- **V1CHK** (the ARM wrapper with fork 'v1') equals the committed S5E episode; the guard never differs.
- **ARM pipeline checks** (48600; seeds 145990 / 145991 / 145992) are all ok: tele record + sync checks, stage / difficulty, learned check, Bombs by source.
  - S3N cleared (6 learned Bombs).
  - S5E: 15,006 frames.
  - S6E: 25,874 frames.
- **Replays digest-equal 3/3.**
- Driver: `research/rsi/m120_laser_telegraph.py`, a thin wrapper over pinned m115 6ac5d535 → m112 4f580ac7, structured like M119's driver, with ARM = tele_r6 in the S30F guard.

## Preregistration

T-20261128-396 @ 8419fc8a; CP1 spec m120-cp1-20261213 @ acabcba1.

## CP1 — MISS_STOP (`cp1.json`, `cp1/`; fan-out run 49069958265)

**Run:** 3 runner jobs, all rc 0, 144/144 val episodes, nothing cut, 2,296,600 decisions.

| job | CPU | wall time |
|---|---|---|
| 48500 | Intel 6975P-C | 63.5 min |
| 48600 | Intel 6975P-C | 55.9 min |
| 48700 | AMD EPYC 9V74 | 71.4 min |

`recompute --cp cp1` reproduces the verdict.

| stage | ARM (tele_r6) mean | REF (v1) mean | ARM/REF | needed (pass / unambiguous) | genuine clears ARM / REF |
|---|---|---|---|---|---|
| S6E 30k | 20,532.38 | 17,634.46 | **1.164** | ≥ 1.08 / ≥ 1.15 ✔ | 0 / 0 |
| S5E 30k | 16,889.79 | 18,053.79 | **0.936** | ≥ 1.00 ✘ | 6 / 7 |
| S3N 20k | 17,249.92 | 15,723.96 | **1.097** | ≥ 0.97 / ≥ 1.00 ✔ | 17 / 12 |

- **Rule result:** S5E < 1.00 → **miss**. S6E ≥ 1.00, so it is not FALSIFIED. Per the preregistration this is **MISS_STOP**: stop and wake the supervisor. No CP2 or dev episode was played.
- All 42 reported clears are genuine. The pooled S5E+S6E ratio is 1.049 (report only).
- **Per lineage, ARM/REF:**

| stage | 48500 | 48600 | 48700 |
|---|---|---|---|
| S5E | 1.073 | **0.739** | 1.019 |
| S6E | 1.021 | 1.428 | 1.111 |
| S3N | 1.127 | 1.018 | 1.141 |

  The S5E miss comes entirely from lineage 48600: 14,401 vs 19,494, with clears 1 vs 3.
- **Report only:**
  - **Override rate:** S5E 6.2 % vs 3.9 %; S6E 7.5 % vs 4.9 %; S3N 3.7 % vs 3.0 %.
  - **Telegraph seen** on 6.0 % (S5E) / 4.0 % (S6E) / 1.8 % (S3N) of ARM decisions.
  - **Guard action differs from v1's** on 2.2 % / 1.7 % / 0.7 % of decisions.
  - **Confirmed Bombs (rule / learned / both):**

| stage | ARM | REF |
|---|---|---|
| S5E | 55 / 54 / 12 | 24 / 54 / 17 |
| S6E | 91 / 16 / 0 | 9 / 50 / 2 |

  - **Mechanism** (life losses with an override in the prior 30 decisions):

| stage | ARM | REF |
|---|---|---|
| S6E | 54/74 | 57/75 |
| S5E | 59/73 | 62/78 |
