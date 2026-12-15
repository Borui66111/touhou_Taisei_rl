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
