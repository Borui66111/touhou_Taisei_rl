# M33: are the gate's "unjustified stays" oracle-fatal? (brief 2026-11-30-c)

Preregistration T-20261128-129 (commit f867819); result T-20261128-130. Driver `research/rsi/m33_stay_oracle_audit.py`.

**Verdict: TEACHER-DISAGREEMENT (H33 SUPPORTED).** Pooled f_U = 23/300 = **0.077** (≤ 0.10); f_J = 25/300 = 0.083.

FREEZE gate v2 flags a stay as unjustified when the E2 teacher rates some move > 5 better. Measured against the simulator oracle `M25_BESTOF_H120`, flagged stays are no more often fatal than the stays the gate accepts.

## Design

- **Students.** The three committed E17 AUX-TEACHER candidates. They act by deterministic masked argmax with skills NONE.
  - Pass 1 uses `torch_ppo.evaluate`, exactly as in their evaluation.
  - Pass 2 recomputes the same argmax at every replayed decision; it reproduced 73,401/73,401 decisions.
- **Seeds.** Training seeds 47600–47603. These are disjoint from the students' PPO seeds (47000–47017), the dev seeds and the sealed seeds. The fallback seeds were not needed: 3,400 flagged stays were found.
- **Strata per student**, over vulnerable decisions:
  - **U:** 100 flagged stays.
  - **J:** 100 non-flagged stays, matched to U by decile of the teacher's best score. No bin shortfall.
  - **M:** 50 moves.
- **Oracle.** Full 18-action outcomes per state:
  - The action is held for 8 frames. Then the E2 teacher continuation runs; the E13 ORACLE-48500 student continuation runs only if the teacher continuation is hit.
  - H = 120, `alive_drop` hit rule. Each continuation stops at its first hit.
  - K = 0 reference: the audited student's own policy from t = 1.
- **f** = share of the stratum's states where the chosen action is oracle-fatal while at least one action is oracle-safe.

## Result (f = truly unjustified share)

| student | f_U | f_J | f_M | U pre-hit / elsewhere | J pre-hit / elsewhere | teacher-label fatal U / J |
|---|---|---|---|---|---|---|
| 48500 | 0.04 | 0.02 | 0.00 | 4/24 / 0/76 | 2/20 / 0/80 | 0.01 / 0.03 |
| 48600 | 0.13 | 0.18 | 0.00 | 12/27 / 1/73 | 16/25 / 2/75 | 0.00 / 0.19 |
| 48700 | 0.06 | 0.05 | 0.00 | 5/29 / 1/71 | 4/13 / 1/87 | 0.06 / 0.05 |
| **pooled** | **0.077** | **0.083** | 0.00 | **21/80 = 0.26 / 2/220 = 0.009** | **22/58 = 0.38 / 3/242 = 0.012** | 0.023 / 0.090 |

- **No state has an empty safe set.** The mean safe-set size is 16.1 (U), 16.4 (J) and 17.7 (M) of 18 actions.
- **Precision of the flag:** P(chosen fatal | U) = 0.077, against the base rate P(chosen fatal | J) = 0.083.
- **Chosen-action deaths inside the 8-frame hold:** U 1/23, J 10/25.
- **K = 0 hit rate within 120 frames:** U 0.27, J 0.19, M 0.08.
- **Where the danger is:** the stays that matter are in the 120 decisions before a student hit, flagged or not: 0.26 for U, 0.38 for J. Elsewhere both are about 1%.

## Checks

- **Before preregistration** (`checks/`, 70,987 decisions):
  - the lazy early-stop continuations equal the committed M19 / M25 outcomes (108/108 teacher outcomes, 14/14 student outcomes);
  - fork vs fresh agree on 12/12 pairs;
  - the pass-1 code reproduces the committed E17 evaluations on 42152 for all three students: alive frames, full action sequence, and the gate's unjustified count.
- **In the run:**
  - fork vs fresh agree on 12/12 pairs (4 teacher, 4 student, 4 K = 0);
  - replay digests match at every decision;
  - every fork ran with 1 thread;
  - the selection reproduces;
  - `recompute` is identical.

## Decisions

1,911,198 in total, under the 2.5M hard stop:

| part | decisions |
|---|---|
| checks | 70,987 |
| rollouts | 73,401 |
| replays | 73,401 |
| lookahead | 1,649,727 |
| fidelity | 43,682 |

24 jobs ran, all rc 0. The longest took 252 s; the whole run took 00:28–00:42 UTC.

## Files

- `rollouts/`: pass-1 steps and reports per (student, seed).
- `selection/`: strata.
- `labels/`: full outcomes per state, plus meta.
- `fidelity/` + `fidelity.json`.
- `oracle_states.jsonl.gz` + `DATASET_CARD.json` (§6).
- `result.json`, `jobs.json` and `SHA256SUMS`.

`python3 research/rsi/m33_stay_oracle_audit.py recompute --out-dir <this dir>` reproduces the result.
