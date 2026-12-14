# M39: gate v3 — oracle-grounded freeze rule, tooling + backfill (brief 2026-11-30-d)

Ledger T-20261128-140 (kind measurement). Tooling: `research/rsi/idle_audit.py` (`gate_v3_counts`, `gate_v3_sample`, `wilson_interval`, `u3_estimate`, `freeze_gate_v3`; opt-in, the v1/v2 code is byte-identical to d8fe497, tested). Backfill: `research/rsi/m39_gate_v3_backfill.py`. **0 simulator decisions**: only committed M33 and M36 files are read (their sha256 are in `result.json` → `inputs_sha256`).

## Definition (brief M39, implemented exactly)

- **Population.** One policy's own vulnerable decisions (alive and not invulnerable) on a fixed set of training seeds.
- **Cells.** Every stay falls in one cell c = window × flag:
  - window: `pre_hit` (within the 120 decisions up to and including a hit of that policy, `oracle_lookahead.pre_hit_indices(steps, anchor='hit')`) or `elsewhere`;
  - flag: gate v2's unjustified-stay rule (stay and E2 max score − score[chosen] > 5) fires or not.
- **u_c** = share of the cell's sampled stays that `M25_BESTOF_H120` shows fatal while ≥ 1 action is safe.
- **U3** = Σ_c (N_stay,c / N_vulnerable) · u_c = unjustified stays per vulnerable decision.
- **Intervals.** Wilson 95% per cell. U3 gets the weighted sum of the cell bounds (conservative), plus a Wilson-quadrature interval and a delta-method normal interval.
- **Proposed rule (report-only):** FAIL if U3 > max(2 × U3_ref, 0.005), U3_ref = E2 teacher on teacher-driven states.

## Data and QA-11 (adopted before any number was computed)

- **Students:** the three E17 AUX-TEACHER students on their own M33 rollouts (training seeds 47600–47603).
  - Cell counts come from `rollouts/*.steps.jsonl.gz`.
  - Samples come from `labels/` (full 18-action outcomes).
  - M33's U stratum is a uniform sample of all flagged stays, so within a flagged cell it is uniform.
  - M33's J stratum was matched to U by decile of the teacher's best score, so it is **not** uniform within the unflagged cells. Each J state carries its design weight N_unflagged,bin / n_J,bin, u_c is the weighted (Hájek) share, and the interval uses Kish's effective n. Unweighted shares are reported next to it.
- **U3_ref (QA-11 a):** the E2 teacher on M36 **set B only**, its own rollouts of 47004–47007.
  - The pre-hit stratum is a uniform sample of pre-hit vulnerable decisions. Its stays fill pre_hit/not_flagged.
  - The uniform stratum, restricted to states outside pre-hit windows, is a uniform sample of those. Its stays fill elsewhere/not_flagged.
  - 2 uniform states inside a window are not used.
  - E2 executes its own first argmax, so regret = 0 and both **flagged cells are empty by construction (QA-11 d)**. This is checked on all 33,723 vulnerable decisions: 1 executed action is not the first argmax of the logged scores, a tie at log precision (regret 0.0); 0 stays have regret > 5.
- **Off-policy, no U3 (QA-11 b, c):**
  - set A = E2 and v3-m3 labels on E8 child-48600 states;
  - v3-m3 labels on set B (E2-driven states). v3-m3 has never driven a committed training-seed rollout.

## Result

| policy (own states) | N_vul | stays / vul | U3 | Wilson-quadrature 95% | bound-sum 95% | gate v3 (proposed) |
|---|---|---|---|---|---|---|
| **E2 teacher (U3_ref)** | 33,723 | 0.690 | **0.0037** | 0.0019–0.0442 | 0.0019–0.0468 | reference (limit 0.0074) |
| E17 AT-48500 | 28,603 | 0.665 | 0.0037 | 0.0018–0.1078 | 0.0011–0.1168 | PASS |
| E17 AT-48600 | 17,618 | 0.721 | **0.0211** | 0.0131–0.1678 | 0.0102–0.1804 | **FAIL** |
| E17 AT-48700 | 21,192 | 0.699 | 0.0065 | 0.0033–0.1416 | 0.0015–0.1558 | PASS |
| E17 AT arm (N_vul-weighted) | 67,413 | | 0.0091 | | 0.0036–0.1457 | FAIL |

Cells: stays in cell · sampled fatal-while-safe / n · weighted u (unweighted) · Wilson 95%.

| policy | pre_hit / flagged | pre_hit / not flagged | elsewhere / flagged | elsewhere / not flagged |
|---|---|---|---|---|
| E2 | 0 (empty by construction) | 623 · 8/40 · 0.200 · 0.105–0.348 | 0 (empty by construction) | 22,651 · 0/60 · 0.000 · 0–0.060 |
| 48500 | 298 · 4/24 · 0.167 · 0.067–0.359 | 615 · 2/20 · 0.089 (0.10) · 0.020–0.321 | 1,321 · 0/76 · 0 · 0–0.048 | 16,796 · 0/80 · 0 · 0–0.177 |
| 48600 | 208 · 12/27 · 0.444 · 0.276–0.627 | 616 · 16/25 · 0.418 (0.64) · 0.198–0.678 | 493 · 1/73 · 0.014 · 0.002–0.074 | 11,393 · 2/75 · 0.001 (0.027) · 0–0.228 |
| 48700 | 224 · 5/29 · 0.172 · 0.076–0.345 | 601 · 4/13 · 0.126 (0.31) · 0.021–0.491 | 856 · 1/71 · 0.014 · 0.002–0.076 | 13,128 · 1/87 · 0.001 (0.012) · 0–0.218 |

**Pre-hit stays vs moves (sampled, fatal while ≥ 1 safe):**

| policy | stays | moves |
|---|---|---|
| E17 AT students, pooled | 43/138 = 0.31 | 0/12 |
| E2 on its own set-B states | 8/40 = 0.20 | 16/60 = 0.27 |

So E2's pre-hit stays are not worse than its pre-hit moves. The students' pre-hit move sample is tiny (M33 drew M uniformly over all moves).

**Off-policy label statistics** (stay labels fatal while safe / stay labels; move labels likewise; pre-hit | uniform stratum):

| labels | states | pre-hit stays | pre-hit moves | uniform stays | uniform moves |
|---|---|---|---|---|---|
| E2 | set A (E8 child-48600 states) | 4/20 | 18/80 | 0/59 | 2/41 |
| v3-m3 | set A | 4/25 | 11/75 | 0/67 | 2/33 |
| v3-m3 | set B (E2 states) | 12/48 | 12/52 | 1/65 | 0/35 |

## Reading (not a verdict; gate v3 is report-only until the supervisor accepts it)

- **U3_ref = 0.0037.** E2's U3 comes entirely from its pre-hit stays (1.8% of vulnerable decisions × 0.20). Elsewhere, 0/60 of its stays are fatal.
- **Students.** 48500 equals E2 (0.0037). 48700 is 1.75× E2. 48600 is 5.7× E2, and its U3 bound-sum lower bound (0.0102) is above the rule's limit (0.0074).
  - The ordering follows M33's per-student f (48600 worst).
  - Most of each student's U3 comes from the two pre-hit cells. Those cells hold only 3–5% of vulnerable decisions.
- **Resolution — the limitation that matters for M40.** Every upper bound is dominated by the elsewhere/not_flagged cell. It holds 59–67% of vulnerable decisions, and its committed samples are small (E2 n = 60) or heavily weighted (students' Kish n_eff 13–18, because M33's J stratum followed U's deciles). With 0 fatal stays observed, a cell that size needs about **450–510 samples** for its own Wilson bound to stay under the 0.005 floor (`resolution_note`). The pre-hit cells need 5–24. A ≤ 100-stay-per-cell sample (brief M40) can therefore estimate U3 but cannot resolve PASS/FAIL against max(2·U3_ref, 0.005), unless the elsewhere cell is sampled more heavily.
- **Weighting matters.** For 48600, the unweighted J shares give U3 0.045 vs 0.021 weighted. J follows U's teacher-score deciles, so it over-represents the low-score (more threatened) states relative to all unflagged stays.

## Limits

- Backfill only: no new lookahead. Cells come from 4 seeds per policy, and the dev/training seeds share long prefixes (F2).
- U3_ref is one teacher on 4 seeds. Its own interval (0.0019–0.044) is wide, so the factor-2 rule inherits that uncertainty.
- The oracle is a lower bound on safety (best-of {E2, E13 student} continuations). "Fatal while safe" can overstate unjustified stays when no continuation finds the escape.
- J weights assume M33's bin edges and per-bin simple random sampling. Both are verified: the bins' counts equal `want_per_bin`.
- The pre-hit window anchors on the policy's own hits, so policies that are hit less have fewer pre-hit decisions. That effect is included in U3 by design.

## Checks (all pass, `all_checks_pass`)

- **Students:**
  - the flag recomputed from the logged scores equals the step's flag on every vulnerable decision (28,603 / 17,618 / 21,192);
  - N_vulnerable, flagged, unflagged and pre-hit counts equal M33's selection info;
  - the labels' pre_hit flags equal the recomputed windows;
  - J per-bin counts equal `want_per_bin`;
  - U/J/M f counts equal M33's committed `per_student` result.
- **E2:**
  - N_vulnerable 33,723 and pre-hit 1,440 equal M36 `set_b_pass1.pool_sizes`;
  - the selection's window flags match;
  - the E2 label equals the executed action on all 200 set-B rows.

## Reproduce

`python3 research/rsi/m39_gate_v3_backfill.py recompute --out-dir research/rsi/evidence/m39_gate_v3_backfill_20261130` → `recompute_identical: true` (also run by `test_m39_gate_v3_backfill.py` in CI's pure step).

## Note (CI fix after 720b2be)

The first commit's `result.json` was computed with Python's built-in float `sum()`. Its order of summation differs between Python 3.11 (CI) and 3.12+, so the CI recompute differed in the last digit. All gate-v3 float sums now use `math.fsum` (exact), and `recompute` is identical on Python 3.11, 3.12 and 3.13. The values change by at most 2.8e-17. The metrics in ledger event T-20261128-140 were written by the pre-fix code and differ from this `result.json` only at that level; every rounded number is unchanged.
