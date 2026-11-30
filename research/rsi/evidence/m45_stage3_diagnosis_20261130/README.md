# M45 — why does the v3-m3 teacher die at decision 635 on Stage 3 Easy? (brief 2026-11-30-e)

Preregistration: ledger **T-20261128-146** (commit fd8ab21). Result: ledger T-20261128-147.
Driver: `research/rsi/m45_stage3_diagnosis.py` (unchanged between preregistration and run; after the run,
`finalize` gained two **post-hoc, report-only** fields — `velocity_export_check_post_hoc` and
`rule3_scoring_conditions_also_met` — that do not enter the classification).
`risk_aware_scores_geom` is unchanged; QA-13 (laser radius) not touched (no lasers near these deaths).

## Classification: **NONLINEAR** (rule 2, preregistered order)

The bullet that hits (spawn 11105, collision size 7×7, flags 16640, age 187) has a **max linear-extrapolation
residual of 42.3 px at k = 14** (threshold 3 px). Rule 1 (TRAPPED) does not match: the oracle safe set is
never empty (0/20 on both seeds). Rule 3's conditions would also have matched — a safe action exists
at 20/20 decisions and v3-m3 is oracle-fatal at 11/20 on both seeds — but rule 2 comes first.

**Mechanism (report only, post hoc):** at the hit decision, **240 of the 492 enemy bullets on screen
are moving (~3 px/frame) while their exported velocity is exactly (0, 0)**. All four bullets within
24 px of the player belong to this group (exported speed 0.0, age 187). For these 240 bullets,
`position − previous_position` equals the true one-frame displacement exactly. The exported
`velocity` matches the displacement on the other 252.

So the v3-m3 teacher, which reads `obs['bullets']` velocity (as do E2 and every student), sees the wave
as **stationary**. In the 60 decisions before the hit it stays on 93% of them, while a 7×7 bullet walks
down-left into the player: its true clearance goes 11.9 → 8.9 → 5.9 → 3.0 → 0.16 → 0 px over the last
six decisions. The teacher's risk term never sees the bullet approaching. That is why the score terms
favouring the fatal action over the best safe one are dominated by **position** (16/22) rather than bullet
risk (6/22).

**Fix direction for teacher v3.1** (not done here): a motion model that takes velocity from
`position − previous_position` (both already exported by the FFI, `taisei_ffi.Projectile`)
wherever the exported velocity is zero or inconsistent. The same applies to the observation's
bullet-velocity features (TSKILL3 / a schema bump).

## Numbers

| | 47900 | 47901 | 47902 | 47903 |
|---|---|---|---|---|
| first hit (decision) | 635 | 635 | 635 | 635 |
| enemy bullets at hit decision / obs active slots | 492 / 64 | 492 / 64 | 492 / 64 | 492 / 64 |
| hitting bullet, max residual | 42.30 px (k 14) | same | same | same |

The prefixes to the first hit are identical on all four training seeds and equal to dev seed 42152's
(`prefix_identical_part_b_vs_dev` true). Part a shows 8/8 dev seeds share an identical prefix with the
first hit at 635. So **n_eff = 1** for this event.

Residuals by size class (bullets within 48 px in the 60 decisions before the hit):

| size class | bullets | over 3 px | max residual |
|---|---|---|---|
| 7×7 | 20 | 20 | 42.3 px |
| 6×12 | 20 | 20 | 36.2 px |
| 9×12 | 8 | 0 | 2.45 px |

Oracle probes (`M25_BESTOF_H120`, 20 decisions before the hit), identical on 47900 and 47901:

- safe set non-empty 20/20, of size 6–13;
- v3-m3 action fatal 11/20, E2's action fatal 9/20;
- the K = 0 v3-m3 policy is hit at every probe, at exactly the remaining distance to the hit.

Part a (dev 42152–42159, decisions 515–647):

- v3-m3 stay share is 0.88, and its action differs from E2's on 15% of states;
- the identical-action streak ending at the hit is 7;
- the trace's nearest centre separation at the hit is 1.7 px (7×7);
- the projectile count is 508.

E2's first hits are 1357–2657, with no identical prefix.

## Validity

- **Pipeline check before prereg:** the M45 rollout child on dev seed 42152 reproduced M37's committed
  `s3_m3/42152` trace (1,500/1,500 actions, alive flags and E2 labels; first hit 635).
- **Replays:** digests were checked at every replayed decision, with 1 thread at every fork
  (oracle_nothreads + TAISEI_LOG_ASYNC=0).
- **Fidelity:** fork vs fresh 4/4 (teacher ×2, K = 0, student).
- **Recompute:** `python3 research/rsi/m45_stage3_diagnosis.py recompute --out-dir <this dir>` gives
  `recompute_identical: true`.

## Decisions

The run used 70,519 decisions: pipeline check 1,500, rollouts 4 × 1,500, oracle labels 30,233 + 30,143
(lookahead 29,598 / 29,508), and fidelity ≈ 2,643. There were also 7,654 decisions of engineering smoke
on seed 47950 before prereg, not committed. The total, 78,173, is under the hard stop of 120,000.

## Files

- `pipecheck/` and `SHA256SUMS.prereg`;
- `rollouts/<seed>.{steps,report}.jsonl.gz`, `.dump.json.gz` (enemy-bullet snapshots from 61 decisions
  before the hit through the hit state) and `.log`;
- `labels/<seed>.labels.jsonl.gz` (18-action outcomes, score terms, K = 0), `.meta.json` and `.log`;
- `fidelity/`, `jobs.json`, `result.json` and `SHA256SUMS`.
