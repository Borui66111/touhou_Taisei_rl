# M140 — do the Stage 3 Hard and Stage 4 Normal frontier rows hold on fresh seeds? (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261215.md`, lane B, M140 (supervisor Cycle 99). Driver
`research/rsi/m140_fresh_frontier.py` (thin wrapper over the pinned `m137_frontier_b89_rows.py` 0312b215) +
`research/rsi/test_m140_fresh_frontier.py` (9 tests). **Calibration task: it corrects the scoreboard and is not itself a
verified improvement.**

**H140:** on fresh seeds the M121 ARM stack beats B89-COMBO on S3H; S4N is undecided (two-sided).

## Design

- **K1 = B89-COMBO** (cand `m106_bomb_of_<p>`) = M137's REF; **K2 = M121 ARM** (cand `m137_comb_of_<p>`) = M137's ARM.
  Children, runner, loader, checks and reports are M137's code; this file only rebinds names (rows, seeds, jobs, out dir,
  task ID, budget, seed scan), replaces the CP1 rule and verdict roll-up by this brief's, queues one job per lineage × row
  and adds the fresh-vs-dev report. No pinned file is edited.
- Fresh seeds (lane B block 168000–168999, scanned free): **S4N 168000–168031**, **S3H 168100–168131**, × 3 lineages (48500 /
  48600 / 48700) = 96 episodes per stack and row, 384 in total. Pipelines 168990 (S4N) / 168991 (S3H), K2 lineage 48600, step
  0 only (168992–168993 unused). 20k cap, deterministic, wall mask on, Bombs allowed. No dev (beyond the step-0 identity
  re-runs of committed episodes), no sealed.
- Seed scan note: 168652 appears inside the sha256 digest of the library in T-144 / T-145. Digits inside a 40–64 character
  hex digest are blanked before the text scan (disclosed); nothing else in the ledger falls in the block.

## Criteria (brief, verbatim in substance; one checkpoint, CP1 = final)

Per row, D = genuine clears K2 − K1 of 96 and R = value ratio K2 / K1 (value = cap if cleared else alive frames):
- **K2 holds the row:** D ≥ +8 AND R ≥ 1.02. **K1 holds the row:** D ≤ −8 AND R ≤ 0.98. Otherwise **tied** (report both stacks
  on the scoreboard).
- **H140 SUPPORTED** iff K2 holds S3H; **FALSIFIED** iff S3H D ≤ 0; else INDETERMINATE.
- Report: clears per lineage; fresh vs dev clear rate per stack and row with 95 % Wilson intervals; a seed-paired comparison.
- Fallback: tied / K1 → the scoreboard S3H row is marked "not confirmed on fresh seeds".

**Budget:** ≤ 6.5M decisions, hard 7.8M = checks 300,000 + 6 jobs × 1,250,000. One job's own worst case is 1,280,960 (64 eps); if
its stop ever cut an episode, the row would be INCOMPLETE, not silently shortened. Jobs ≤ 330 min. A fan-out spec holds at
most 3 jobs, so the two rows use two specs with one job_id.

## Step 0 checks — PASS (128,897 decisions ≤ 300,000; local 2 cores, pinned math env; library b24fcb6b…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins, model gates (6 candidates) and committed runner manifests OK; seed block 168000–168999 free (77,159 seed integers).
- K1 identity exact on every field vs the committed B89 dev episodes 48600 / 42152 on S1L, S4N (M113 CP2) and S3H (M117
  CP2); K2 identity exact vs committed M121 CP2 ARM S3N 48600 / 42152 incl. the comb record. Committed B89 dev recount
  S4N 39, S3H 8.
- K2 pipelines (never counted): S4N 168990 genuine clear, 17,037 frames, 2 deaths, 2 Bombs; S3H 168991 genuine clear,
  16,113 frames, 2 deaths, 7 Bombs; stage / difficulty / learned / comb checks OK; confirmed Bombs rule 5, learned 4;
  replays digest-equal 2/2.

Run order: M140 was started while M138's CP2 jobs were running on GitHub-hosted runners (independent task, own seeds and
budget; > 3 h of session left), not after M138's verdict. M138's CP2 results were not known when M140 was preregistered.

## Preregistration

**T-20261128-449 @ cd58dca6** (criteria above, verbatim from the brief). Specs m140-cp1-20261215-s4n @ 2180a5e7 and -s3h @
f0e23d41 (one job_id, two specs).

## CP1 (= final) — S3H: K2 HOLDS; S4N: TIED → H140 SUPPORTED

Fan-out runs **49475677609** (S4N: 48500 EPYC 9V45 66.7 min, 48600 EPYC 9V45 69.2 min, 48700 EPYC 7763 98.6 min) and
**49475696096** (S3H: 48500 EPYC 9V74 125.5 min, 48600 EPYC 9V74 159.2 min, 48700 EPYC 9V45 91.8 min); 384/384 rc 0, nothing
cut, **5,154,368 decisions**; `collect` → `cp1.json`; `recompute --cp cp1` reproduced; a separate raw recount gives the same
clears and means. All 175 reported clears genuine.

| row (96 eps per stack) | K1 B89-COMBO clears / mean | K2 M121 ARM clears / mean | D | R | verdict |
|---|---|---|---|---|---|
| S3H | 7 / 9,787.48 | **33** / 13,008.26 | **+26** (≥ 8) | **1.329** (≥ 1.02) | **K2 HOLDS** |
| S4N | 64 / 17,594.59 | 71 / 18,425.88 | +7 (< 8) | 1.047 | **TIED** |

S4N misses the K2 bar by one clear and is reported as tied, as preregistered.

| stack, row | fresh clears (95 % Wilson) | dev clears (95 % Wilson) | fresh per lineage 48500 / 48600 / 48700 |
|---|---|---|---|
| K2, S3H | 33/96 = 34.4 % (25.6–44.3) | 12/48 = 25.0 % (14.9–38.8) | 14 / 13 / 6 |
| K1, S3H | 7/96 = 7.3 % (3.6–14.3) | 8/48 = 16.7 % (8.7–29.6) | 2 / 1 / 4 |
| K2, S4N | 71/96 = 74.0 % (64.4–81.7) | 32/48 = 66.7 % (52.5–78.3) | 21 / 28 / 22 |
| K1, S4N | 64/96 = 66.7 % (56.8–75.3) | 39/48 = 81.3 % (68.1–89.8) | 18 / 25 / 21 |

Seed-paired (96 lineage × seed pairs): S3H both clear 2, only K1 5, only K2 31, neither 58; K2 value higher on 70, lower on
24. S4N both 50, only K1 14, only K2 21, neither 11; K2 higher on 27, lower on 19.

**Reading.**
- S3H: the K2 lead is confirmed and larger than on dev. The dev worry that 8 of 12 clears came from lineage 48500 does not
  hold here: 48600 clears 13/32 (1/16 on dev); 48700 is the weakest (6/32).
- S4N: B89-COMBO's dev lead (39 vs 32) does not reappear. Neither stack holds the row; both belong on the scoreboard. K1's
  dev rates are above its fresh rates on both rows, the direction expected if dev picked it, but every fresh / dev interval
  pair overlaps.
- 96 episodes share 32 seeds across 3 lineages, so the Wilson intervals are somewhat too narrow.

Report only: deaths K1 / K2 S3H 280 / 247, S4N 179 / 168; confirmed Bombs rule + learned + both: S3H 46 + 329 + 6 vs 109 + 353
+ 6, S4N 31 + 191 + 1 vs 121 + 201 + 2; stock empty at the life loss S3H 85/292 vs 109/250, S4N 25/180 vs 62/168; override
rate S3H 6.0 / 6.8 %, S4N 4.8 / 4.8 %.

**Decisions M140: 5,283,265** (checks 128,897 + CP1 5,154,368) ≤ 6.5M budget. Calibration task: not itself a verified
improvement. No dev episode beyond the step-0 identity re-runs; no sealed seed touched.
