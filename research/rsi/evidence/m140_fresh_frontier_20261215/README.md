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
