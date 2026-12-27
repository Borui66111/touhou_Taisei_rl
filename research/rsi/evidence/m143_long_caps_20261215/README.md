# M143 — Training episodes that reach the second half of the late stages (lane A, LONG, training)

**Brief:** `claude/taisei-rsi-worker-brief-20261215-c.md`, lane A §2 (supervisor Cycle 101). LONG, run 1 of ≤ 3. Training driver
`research/rsi/m143_long_caps.py`, evaluation driver `research/rsi/m143_long_eval.py`, tests `test_m143_long_caps.py`.

## Preregistration

**Why.** Training episodes are cut at 10,000 frames on every stage except Stage 1, but these stages are judged at 20,000–30,000.
Re-checked on the committed M139 steps logs before this task: no training episode passes 10,000 decisions; finished episodes
cut at the cap: S5E 16/19, S6E 18/19, S4H 11/22, S3H 7/51.

**H143:** letting Stage 4 / 5 / 6 training episodes run to the evaluation cap lifts the frontier stack on S4H, S5E and S6E more
than the same training with the 10k cap.

**Arms** (matched; per lineage 48500 / 48600 / 48700; same evaluation child = the M121 ARM stack, only the model differs):

| Arm | Model |
|---|---|
| **REF** | LATEH-125 (M139 `cp1_model_phase125.pt`, frozen; gate: sha of T-20261128-456 == file == state == runner manifest) |
| **SHORT** | LATEH-125 (model + Adam) trained on indices 126–143, all training caps 10,000 as M139 |
| **LONG** | the same, only difference `m61.TRAIN_CAP`: **S4 = 20,000, S5 = S6 = 30,000** (S3 stays 10,000) |

**Training.** The M139 recipe byte for byte (pinned m139 e995749b… and, through it, m111 / m114 / m106 / m90 / m87 / m75 / m67 /
m61) with one shared schedule, j mod 6 → **0 S3H, 1 S5E, 2 S4H, 3 S3H, 4 S6E, 5 S4H** (S3H 6, S4H 6, S5E 3, S6E 3 phases; S3E
dropped). 25,088 decisions per phase in both arms, the same rollout seed blocks and torch seeds. FIFO windows (movement and
skill aux) = M139's indices 118–125, rebuilt by digest-checked replay. Phase 126 (S3H) has identical settings in both arms, so
its rollouts must be identical: checked on the outputs and reported.

**Seeds (lane A, scanned free):** rollouts 171000–171199 / 171200–171399 / 171400–171599. Val S4H 174000–174011 (20k), S5E
174100–174111, S6E 174200–174211 (30k), S3H 174300–174307 (20k). Pipelines 174990 / 174991. Smoke: the standing 47900+. Dev
42152–42167 at CP2 only. No sealed seed.

**Value** = cap if cleared else alive frames. **R(X/Y)** = the mean over the rows S4H, S5E, S6E of (mean value of X / mean value
of Y). **C** = genuine clears over the same three rows (108 val episodes per arm). Genuine clear = M112's rule (M97 native
checks; difficulty and stage at every step). Bombs allowed.

**CP1** (after index 143; val; 3 arms × 3 lineages × 44 seeds = 396 episodes). Chosen arm = higher R(arm/REF); tie → more
clears; tie → LONG.

- PASS unambiguous → self-continue to CP2: R(chosen/REF) ≥ **1.08** AND C ≥ REF **+4** AND S3H value ratio ≥ 0.92 AND every
  reported clear genuine.
- Borderline → END, wake the supervisor: R ≥ 1.04 AND C ≥ REF (S3H ≥ 0.92).
- FALSIFIED (final): R(chosen/REF) < 1.00. Anything else: miss → END, wake the supervisor.
- Any integrity failure → END, wake the supervisor.

**Cap claim** (decided at CP1, separate from the improvement claim; LONG vs SHORT): SUPPORTED iff R(LONG/SHORT) ≥ 1.08 AND
C(LONG) ≥ C(SHORT) + 3; FALSIFIED iff R ≤ 1.00; else INDETERMINATE. **Mechanism gate:** at least 25 % of LONG's S4H + S5E + S6E
training decisions lie past frame 10,000; if not, the treatment did not happen and the cap claim is INDETERMINATE whatever R says.

**CP2** (dev, chosen arm only: S4H, S5E, S6E, S3H, 48 episodes each). REF dev = the committed M139 CP2 episodes for S3H / S4H /
S5E; REF S6E is run here (48 episodes).

- **SUPPORTED** iff C(dev, S4H + S5E + S6E) ≥ REF **+6** of 144 AND R ≥ **1.05** AND S3H clears ≥ REF − 4 AND every reported clear
  genuine AND the lowest-seed clear of each row with a clear replays digest-equal.
- **FALSIFIED** iff C ≤ REF or R < 1.00. Else INDETERMINATE.
- Separate row claim: S6E first capability iff ≥ 3/48 genuine.

**Report:** life losses per 10k frames before / after frame 10,000 for every arm and row; per lineage clears and deaths;
seed-paired comparisons; Bombs rule / learned; stock empty at death; phase lengths and episodes per phase; SHORT vs REF.

**Power** (supervisor simulation on M139 CP1 data): the CP1 pass rate is ≈ 7 % with no effect, ≈ 42 % at R = 1.07, ≈ 90 % at 1.13.

**Limits.** LONG has fewer distinct episodes per phase (more correlated data); three lineages; CP1 picks the better of two arms,
so CP2 decides the improvement.

**Disclosed readings** (fixed before any counted phase or val episode):
1. Every phase of this chain starts with a fresh episode, so one training episode holds at most 25,088 decisions. The 30,000 cap
   of S5 / S6 therefore means "to the end of the phase", and frames 25,088–30,000 are never trained on.
2. "Every reported clear genuine" covers all three arms and all four rows. The integrity check also covers every training phase of
   all six chains (manifest, rows, stage, difficulty, cap, labels, seeds) and the phase-126 identity; a phase-126 mismatch is an
   integrity failure.
3. REF val runs while training runs: REF is frozen, so the order cannot affect it.
4. The mechanism gate counts decisions whose index inside their episode is ≥ 10,000 (one frame per decision).
5. M143 was started before the M139 CP2 verdict, as briefed. If M139 is FALSIFIED before the training is launched, it is not
   launched.

**Budget:** ≤ 16M decisions, hard 19M. Step 0 ≤ 0.8M; six chains × 653,000 at most; nine CP1 jobs × 1,120,660 at most; CP2
(3 × 1,600,960 + 3 × 480,240 + replays at most) launched only if everything fits 19M. Jobs ≤ 330 min.
**Fallback:** cap claim FALSIFIED → the 10k cap stays and horizon length is retired for all stages. Both arms ≤ REF → more training
on these phases is exhausted; LATEH-125 stays the base and the next idea needs a different signal.

## Step 0 — PASS (617,551 decisions, ≤ 0.8M)

| Part | Where | Result |
|---|---|---|
| Training (`checks/train`, 480,256) | fan-out run 49530834966, EPYC 9V45 | LATEH-125 gates ok. Windows of 48600 at 107 (100–107) and at 125 (118–125) digest-equal. **Training child identity exact:** M139's own child re-produced its committed phases 108 and 109 (steps, labels, skill rows, Bomb record, skill summary). **LONG smokes** (14,336 decisions each, index 126): S6E with cap 30,000 plays one episode of 14,336 decisions (4,336 past 10,000); S4H with cap 20,000 plays one of 12,642 (2,642 past 10,000). Past frame 10,000 every row has its label, a valid native movement mask for that label and a skill mask; the cap inside the environment is the LONG cap |
| Evaluation (`checks/eval`, 112,207) | same run, EPYC 7763 | Seed blocks 171000–171599 and 174000–174999 free (81,017 seed integers scanned, 0 hits). REF identity exact on every field, incl. the comb record, vs the committed M139 CP1 ARM episodes 48600 / 159650 (S4H) and 159750 (S6E). Pipelines S4H 174990 and S6E 174991 ok; both replays digest-equal |
| Local wiring check (25,088) | worker session | Window phase 125 of 48600 restored digest-equal before the runner job |

Library: rebuilt on each runner (validate_rebuilt_sim PASS); local 39fff63d…, validate_rebuilt_sim PASS; torch 2.9.1 CPU, pinned
math environment.

## Training — complete; STOPPED before any trained-arm val (3,913,728 decisions)

Runs 49538015596 (LONG) and 49538045242 (SHORT): 6/6 chains 126–143 complete, rc 0, 107–146 min each. Every manifest, window, parent
sha, row, stage, difficulty, cap, episode length and rollout seed check passes on all 108 phases. **Phase 126 is identical in both
arms** for all three lineages (steps, labels, skill rows), so the arms are matched as intended (`train/train.json`,
`train/{short,long}/DATASET_CARD.json`).

| Stage (3 lineages) | SHORT: episodes, mean / max length | LONG: episodes, mean / max length | LONG decisions past frame 10,000 |
|---|---|---|---|
| S4H (18 phases) | 58, 7,786 / 10,000 | 49, 9,216 / 18,784 | 16–20 % per lineage |
| S5E (9) | 27, 8,363 / 10,000 | 19, 11,884 / 17,712 | 24–30 % |
| S6E (9) | 29, 7,786 / 10,000 | 18, 12,544 / 22,093 | 31–46 % |
| S3H (18, same cap) | 77, 5,865 / 10,000 | 74, 6,102 / 10,000 | 0 % |

Two preregistered checks did not pass:

1. **Integrity: the rule-Bomb label check fails on 1 of 108 phases** (LONG 48700, index 139, S5E, seed 171440, decision 13,470).
   The player had just been hit (not alive before the step), the M98 rule requested a Bomb, the native mask allowed it and the game
   accepted it (stock 3 → 1, alive after the step, no death counted): a death-bomb. The recipe labels it 1, which is its own label
   rule (request AND Bomb mask-valid; `check_phase_rows` ok; labels == confirmed Bombs in every phase). The M111 report check used
   here also demands "never on a not-alive state" and flags it. The same event happened once in M114 (T-20261128-389), where no
   criterion used the check; it did not occur in the 108 M111 / M139 phases. Here the label check is part of the preregistered
   integrity condition, so it counts as an integrity failure.
2. **Mechanism gate: 24.85 % < 25 %** of LONG's S4H + S5E + S6E decisions lie past frame 10,000: 224,437 of
   903,168, which is 1,355 decisions short (per lineage 21.5 / 24.9 / 28.2 %; a separate count of the raw steps logs agrees). By the preregistered rule the **cap claim (LONG vs SHORT)
   is INDETERMINATE whatever R says**.

**Decision (preregistered: any integrity failure → END, wake the supervisor).** No criterion was changed. The six trained-arm val jobs
were **not** launched, so a ruling on point 1 can be made before any trained-arm result exists. The REF val jobs (run 49538080951,
frozen model) were already running; their outputs have not been read.

## Amendment A (run 2; before any trained-arm val job)

Supervisor ruling on point 1 (Cycle 102, brief `claude/taisei-rsi-worker-brief-20261215-d.md`): the label condition of the training
integrity check is now, for both arms and every phase, `check_phase_rows` ok AND labels = confirmed Bombs (on the same decisions)
AND every label on a not-alive state is a Bomb the game accepted (stock falls, alive after the step, no death counted on that
step). Any other case is still an integrity failure (`amended_label_check`, tested). No trained-arm val episode existed, and neither
the supervisor nor the worker had read the REF val outputs. With this condition the training report passes: 426 labels on 108
phases, all confirmed, one on a not-alive state (the death-bomb above). M111's stricter check is still reported
(`m111_label_check_ok`).

Point 2 is **not** relaxed: the cap claim (LONG vs SHORT) is **INDETERMINATE, final**, and R(LONG/SHORT) is a description only. The
improvement claim and every other criterion are unchanged.

## CP1 — PASS_BORDERLINE, stopped for the supervisor (396/396 episodes, rc 0; 6,605,724 decisions)

Runs 49538080951 (REF), 49580047605 (SHORT), 49580107021 (LONG); 97–184 min per job. Every reported clear is genuine, stage and
difficulty right at every step, training integrity ok under Amendment A. `recompute` reproduces `cp1.json`; a separate raw recount
(no driver code) gives the same clears, values and pairs.

| Row (val) | Genuine clears REF / SHORT / LONG | Mean value REF / SHORT / LONG | SHORT/REF | LONG/REF |
|---|---|---|---|---|
| S4H (36) | 12 / **19** / 15 | 14,439.5 / 16,412.4 / 15,977.1 | 1.137 | 1.106 |
| S5E (36) | 17 / 15 / 14 | 21,498.0 / 21,276.4 / 19,559.7 | 0.990 | 0.910 |
| S6E (36) | 0 / 1 / 1 | 21,830.5 / 23,787.3 / 23,206.0 | 1.090 | 1.063 |
| **C and R (criterion, 108)** | 29 / **35** / 30 | | **1.0720** | 1.0264 |
| S3H (guard, 24) | 5 / 15 / 11 | 11,817.0 / 15,945.5 / 14,209.2 | 1.349 | 1.202 |

- **Chosen arm = SHORT** (higher R). PASS needs R ≥ 1.08 (has 1.0720) and C ≥ 33 (has 35); S3H 1.349 ≥ 0.92. Borderline rule met (R ≥ 1.04,
  C ≥ REF), so no self-continue. No dev episode was played.
- **Cap claim: INDETERMINATE, final** (mechanism gate). Description only: R(LONG/SHORT) = 0.956, clears 30 vs 35; longer training
  episodes did not look better on any of the four rows (0.973 / 0.919 / 0.976 / 0.891).
- **SHORT vs REF (does plain extra training on this schedule still help?):** probably yes on Hard, not on S5E. S3H seed-paired
  12 / 2 (sign test p ≈ 0.013) and S4H 14 / 7, but S3H is a guard row and does not count in R or C. Over the three criterion rows the pairs are
  27 / 21 (p ≈ 0.47). R per lineage 1.135 / 1.048 / 1.056.
- **Post hoc, not preregistered:** seed-cluster bootstrap 95 % interval of R(SHORT/REF) 0.99–1.16, of R(LONG/REF) 0.95–1.11, of
  R(LONG/SHORT) 0.89–1.04.

Life losses per 10k frames, before → from frame 10,000:

| Row | REF | SHORT | LONG |
|---|---|---|---|
| S4H | 1.33 → 3.75 | 1.20 → 1.97 | 1.11 → 2.74 |
| S5E | 1.23 → 2.54 | 1.21 → 2.86 | 1.83 → 3.01 |
| S6E | 1.12 → 1.56 | 0.62 → 1.75 | 0.61 → 1.85 |
| S3H | 2.73 → 1.60 | 1.97 → 1.16 | 2.36 → 1.23 |

LONG was meant to cut the late rate. Its late rate is below REF only on S4H and S3H, and above SHORT on all four rows.

| Row | Clears per lineage 48500 / 48600 / 48700: REF, SHORT, LONG | Deaths | Bombs rule / learned / both | Stock empty at life loss |
|---|---|---|---|---|
| S4H | 4/4/4, 8/5/6, 5/7/3 | 96 / 78 / 86 | 50/93/2, 47/86/0, 51/104/3 | 32/98, 26/79, 32/87 |
| S5E | 5/5/7, 9/4/2, 3/4/7 | 92 / 94 / 95 | 111/35/26, 117/54/21, 95/85/20 | 48/98, 46/105, 50/115 |
| S6E | 0/0/0, 0/1/0, 0/1/0 | 105 / 107 / 107 | 177/26/3, 198/38/0, 188/50/1 | 63/108, 71/111, 70/111 |
| S3H | 2/3/0, 6/3/6, 5/3/3 | 65 / 53 / 58 | 19/85/5, 26/83/0, 24/79/5 | 25/67, 24/56, 21/62 |

**Limits.** 12 seeds per criterion row, shared by three lineages; the better of two arms was picked on these seeds, which favours it;
runner CPUs differ per job. The first S6 Easy clears (one per trained arm, lineage 48600) are val only and prove no capability.

**Used so far:** 11,137,003 decisions (step 0 617,551 + training 3,913,728 + CP1 6,605,724). CP2, if opened: ≈ 4M expected, worst case 6,343,660,
which fits the 19M hard stop (`cp2-launch` ok).

## Amendment A2 (run 3; before any CP2 job)

The preregistration leaves a borderline CP1 to the supervisor. Supervisor ruling (Cycle 104, brief `claude/taisei-rsi-worker-brief-20261216.md`,
lane A §1): **CP2 is opened with every criterion, seed and arm unchanged**; chosen arm SHORT. Reason given: clears and the S3H guard pass,
only R misses the self-continue bar (by 0.008), the training is paid for, and CP2 gives H143 its preregistered verdict. No dev episode of
M143 had been played.

## CP2 (dev) = final — improvement claim **SUPPORTED** (review_required); cap claim INDETERMINATE (final, unchanged)

Fan-out runs 49631400434 (SHORT) and 49631426369 (REF S6E), 240/240 episodes, rc 0, nothing cut, 48–262 min per job; 4,236,612 decisions +
80,667 replay decisions. REF on S4H / S5E / S3H = the committed M139 CP2 episodes. All 79 SHORT clears and the REF clears are genuine; stage and
difficulty right at every step; the lowest-seed clear of every row replays digest-equal (S4H 42152 / 48500, S5E 42152 / 48500, S6E
42160 / 48700, S3H 42152 / 48600). `recompute` reproduces `cp2.json`; a separate raw recount (no driver import) gives the same clears, means, C and R.

| Row (dev, 48) | REF (LATEH-125) clears (48500 / 48600 / 48700) | SHORT-143 clears | Mean value REF → SHORT (ratio) | Seed-paired SHORT-only / REF-only (sign p) |
|---|---|---|---|---|
| S4H | 13 (4 / 4 / 5) | **28** (10 / 11 / 7) | 14,314.6 → 16,943.5 (1.184) | 23 / 8 (0.011) |
| S5E | 26 (8 / 8 / 10) | 25 (9 / 8 / 8) | 22,703.8 → 22,087.2 (0.973) | 13 / 14 (1.0) |
| S6E | 1 (1 / 0 / 0) | 2 (0 / 0 / 2) | 20,670.4 → 23,677.9 (1.146) | 2 / 1 |
| **C and R (criterion, 144)** | 40 | **55** (bar 46) | **R = 1.1007** (bar 1.05) | 38 / 23 (0.072) |
| S3H (guard) | 26 (9 / 9 / 8) | 24 (9 / 10 / 5) (bar ≥ 22) | 15,421.5 → 15,032.6 (0.975) | 11 / 13 (0.84) |

**Verdict by the preregistered rule: SUPPORTED** (C +15, R 1.1007, guard, genuine clears and replays all hold). **S6E first capability: NOT
SUPPORTED** (2/48, bar 3).

**What this does and does not say:**
- **It supports "the chosen arm beats LATEH-125", and the chosen arm is SHORT,** i.e. 18 more phases with the OLD 10k caps. H143 as worded
  (longer training episodes help more) is **not** supported: the cap claim is INDETERMINATE by the mechanism gate, and LONG was below SHORT on every CP1 row.
- **All of the extra clears come from S4H** (+15 of +15). S5E does not move, at CP1 either. S6E survives longer (value 1.15) but hardly clears.
- **The S4H jump is probably inflated by these seeds.** On M145's fresh seeds the same two models give 39 vs 37 of 96 (value 0.995, pairs 26 / 24).
  LATEH-125 clears 27 % of S4H on dev but 39 % on the fresh seeds, so REF looks unlucky on dev; SHORT clears 58 % and 41 %. Over all three seed sets (post hoc,
  CP1 val 19 vs 12 of 36 included) S4H is 86 vs 62 of 180. The 16 dev seeds have been reused on about 15 rows.
- **S3H points the other way:** up at CP1 (15 vs 5 of 24) and on the fresh seeds (51 vs 44 of 96), slightly down on dev (24 vs 26 of 48).
- Post hoc, not preregistered: seed-cluster bootstrap (16 dev seeds, shared across rows) R 1.04–1.18, C gain +1 to +32.

Together with M145 (D +26 of 384, R 1.048): plain extra training gives a modest average gain over LATEH-125, whose row-by-row location changes with the seeds. No single-row
claim from this table should be used without a fresh-seed check.

Report, REF → SHORT (dev):

| Row | Deaths | Life losses per 10k decisions before / from frame 10,000 | Confirmed Bombs rule / learned / both | Stock empty at the life loss | Shield override rate |
|---|---|---|---|---|---|
| S4H | 128 → 102 | 1.40 / 3.56 → 1.16 / 2.11 | 63 / 146 / 1 → 77 / 121 / 3 | 45/131 → 36/107 | 4.4 → 4.6 % |
| S5E | 117 → 122 | 1.03 / 2.78 → 1.46 / 2.36 | 154 / 61 / 25 → 152 / 74 / 27 | 61/129 → 60/132 | 6.2 → 5.8 % |
| S6E | 142 → 136 | 1.19 / 1.65 → 0.68 / 1.60 | 221 / 36 / 2 → 269 / 35 / 0 | 82/143 → 85/139 | 8.8 → 9.2 % |
| S3H | 106 → 108 | 2.04 / 0.90 → 2.03 / 1.10 | 52 / 178 / 7 → 54 / 146 / 11 | 50/108 → 42/112 | 5.2 → 5.0 % |

Per lineage over the criterion rows (clears REF → SHORT, R): 48500 13 → 19, 1.137; 48600 12 → 19, 1.073; 48700 15 → 17, 1.096.

**Limits.** CP2 was opened by the supervisor after a borderline CP1 (Amendment A2); SHORT was picked as the better of two arms at CP1; REF's dev outcomes on
S4H / S5E / S3H were known; three lineages; runner CPUs differ. The training driver has not been audited yet.

**Used:** M143 total **15,454,282** decisions of 16M (step 0 617,551 + training 3,913,728 + CP1 6,605,724 + CP2 4,236,612 + replays 80,667), 3 of ≤ 3 runs.
