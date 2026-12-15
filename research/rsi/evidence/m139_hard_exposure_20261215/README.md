# M139 — Hard exposure for the late-stage base (lane A, LONG, training)

**Brief:** `claude/taisei-rsi-worker-brief-20261215.md`, lane A §2 (supervisor Cycle 99). LONG, run 1 of ≤ 3. Training driver
`research/rsi/m139_hard_exposure.py`, evaluation driver `research/rsi/m139_hard_eval.py`, tests `test_m139_hard_exposure.py`.

## Preregistration

**H139:** continuing LATE-107 for 18 phases with Stage 3 Hard and Stage 4 Hard phases raises the frontier stack (M121 ARM:
model + learned Bomb head + comb fork) on S3H + S4H.

**Arms** (same evaluation child; only the model differs; lineages 48500 / 48600 / 48700):

| Arm | Model |
|---|---|
| **REF** | LATE-107 (M111 ARM-L `cp2_model_phase107.pt`, frozen; gate: pinned sha AND M111 runner manifest) |
| **ARM** | **LATEH-125** = LATE-107 (model + Adam) trained on indices 108–125 (gate: committed state == runner manifest) |

**Training stack.** M111's ARM-L recipe byte for byte (pinned m111 f180d4f7… → m106 2e6ad936… → m90 / m87 / m75 / m67 /
m61): S30F v1-fork rollouts + M98 rule Bombs, aux movement label = the S30F action on overrides, rule-Bomb skill labels,
skill aux CE, FIFO 200k. **One change = the schedule, j mod 6 → 0 S3H, 1 S5E, 2 S3E, 3 S4H, 4 S3H, 5 S6E** (S3 share 1/2 as
M111; over 108–125: S3H 6, S3E / S4H / S5E / S6E 3 each). Stage 3 labels (Easy and Hard) = the recipe's v3.1 path, as M110's
S3 Normal phases; Stage 4 labels = v3-m3, as M111's S5 / S6. Constants rebound: the stage / difficulty maps,
`m61.N_PHASES` 108 → 126 (as M114), `m61.TRAIN_CAP[4]` = 10,000, rollout blocks, names. The comb fork is not used in training.

**Start state.** Model + Adam of index 107; FIFO windows (movement and skill aux) = M111's own indices 100–107, rebuilt by
digest-checked replay of its committed steps logs (pinned M114's restore / prepare code, 3f34fcd6…, with the source rebound to
M111).

**Seeds (lane A, 159000–159999, scanned free):** rollouts 159000–159199 / 159200–159399 / 159400–159599. Val S3H
159600–159611, S4H 159650–159661 (20k), S5E 159700–159707, S6E 159750–159757 (30k). Report-only learned-only S3E
159800–159803. Pipelines 159997–159999. Dev 42152–42167 at CP2 only (plus the step-0 re-runs of two
already committed dev episodes). No sealed seed.

**Value** = cap if cleared else alive frames. **Genuine clear** = M112's rule (M97 native checks; difficulty and stage at every
step). Bombs allowed.

**CP1** (after index 125; val, both arms, 240 episodes). Pooled = the S3H + S4H val episodes (72 per arm).

- PASS unambiguous → self-continue: pooled ratio ≥ **1.10** AND genuine S3H + S4H clears ≥ REF **+3**.
- PASS borderline → END, wake the supervisor: ratio ≥ 1.05 AND clears ≥ REF.
- FALSIFIED (final): ratio < 1.00. Anything else: miss → END, wake the supervisor.
- Any integrity failure (chain incomplete, row / stage / difficulty check, a non-genuine clear) → END, wake the supervisor.

**CP2** (dev, ARM only, vs committed REF dev: S3H M137 CP2 12/48, mean 11,972.17; S4H M136 CP2 7/48, mean 12,929.19).

- **SUPPORTED** iff S3H + S4H genuine clears ≥ **27/96** (REF 19) AND pooled value ratio ≥ 1.05 AND all reported clears genuine
  AND the lowest-seed clear of each row with a clear replays digest-equal.
- **FALSIFIED** iff clears ≤ 19 or ratio < 1.00. Else INDETERMINATE.
- Secondary (each run only if its val row ratio ≥ 1.05; separate claims): S5E SUPPORTED iff ≥ 26/48 (REF 22, M121) and ratio
  ≥ 1.02; S6E iff ≥ 3/48 (REF 2) and ratio ≥ 1.02.

**Report:** per lineage and row; deaths, Bombs rule / learned, stock empty at death, boss phase of deaths; learned-only S3E
(forgetting); REF's fresh-seed val clears next to its dev clears.

**Confound (disclosed):** there is no matched continuation arm. A gain shows "this continuation helps", not that the Hard phases
alone cause it.

**Disclosed readings.** (1) REF val runs in its own fan-out while training runs: REF is frozen, so the order cannot affect it.
(2) The CP1 integrity check covers every training phase of the three lineages and every reported clear of both arms on all four
rows. (3) "Not SUPPORTED" is the only other outcome of a secondary row; the brief gives it no FALSIFIED bar. (4) The two
smoke phases use the standing smoke seeds 47900+ and not 159990+ as the brief says, because the pinned `torch_ppo` refuses any
smoke seed base outside 47000–47999 (found when the first smoke attempt stopped with that error before any decision).

**Budget:** ≤ 13M decisions, hard 16M. Step 0 ≤ 0.8M; training 3 × 813,000 at most; CP1 6 jobs × 961,000 at most; CP2 per-job
stop = its worst case, launched only if everything fits 16M. Jobs ≤ 330 min.
**Fallback:** FALSIFIED → LATE-107 stays the base and Hard exposure on it is retired.

## Step 0 — PASS (788,338 decisions charged, ≤ 0.8M)

| Part | Where | Result |
|---|---|---|
| Evaluation (`checks/eval`, 75,426) | fan-out run 49462907864, EPYC 7763 | Seed block 159000–159999 free (0 value hits, 0 ledger hits). REF dev recount 12 / 7 / 22 / 2 (S3H / S4H / S5E / S6E) = brief. REF identity exact on every field, incl. the comb record, vs the committed M137 CP2 S3H and M136 CP2 S4H episodes 48600 / 42152. Pipelines S3H 159998 and S4H 159999 ok; both replays digest-equal |
| Training (`checks/train`, 487,632) | same run, Xeon 6975P-C | Windows of 48600 at 107 (100–107) and at 98 (91–98) digest-equal. **Training child identity exact:** M111's own child re-produced its committed phases 99 and 100 (steps, labels, skill rows, Bomb record, skill summary). Learned-only pipeline episode ok. Its two smoke phases stopped with an error before any decision (seed base refused, see reading 4); they are charged 24,576 |
| Smoke (`checks/smoke`, 225,280) | local, 2 cores, pinned math env | After the one-constant fix: S3 Hard and S4 Hard phases of 12,288 decisions at index 108 ok: stage and Hard at every state, rows consistent, 4 / 3 rule Bombs confirmed and labelled |

The training record keeps its own `pass: false` (from the two stopped smokes); the gate `checks_passed()` combines the three
records. Library (local) 17678dc6…, validate_rebuilt_sim PASS here and on the runners; torch 2.9.1 CPU.
