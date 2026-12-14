# M108 — Bomb-rule coverage v2 (lane B): step 0 → **no eligible trigger → FALSIFIED at step 0**

Brief `claude/taisei-rsi-worker-brief-20261211-d.md` task M108 (rank 3, lane B; supervisor Cycle 67). H108: a Bomb
trigger that also fires on imminent unavoidable hits the S30F fallback misses (plus an alive gate) turns the Stage 5 /
Stage 6 Easy near-capabilities into clears without hurting the stages the M98 rule already clears.
Brief step 0: "pick ONE (trigger, T) that maximises the share of life losses with the trigger firing in the 30
decisions before, subject to ≤ 2.0 trigger firings per 1,000 alive decisions on the M100 S3 Easy logs. If no member
meets the rate bound, stop (FALSIFIED at step 0: the risk signal is not separable)."

## Declaration (committed @ c7db3256 BEFORE any member was computed)
`research/rsi/m108_step0_select.py` (docstring) + `step0/declaration.json`:
- Family, T ∈ {2, 4, 6, 8, 10}: **A(T)** policy-chosen TTI ≤ T (the policy's own pick before the shield; logged row
  col 3); **B(T)** played TTI ≤ T (after the shield's pick; logged); **C(T)** min over the valid (wall-masked)
  movement actions of the predicted first hit ≤ T (not logged → recomputed by open-loop re-simulation).
- A member *fires* at an alive decision where its condition holds (stock / Bomb-active gates not applied).
  coverage = share of life losses with stock > 0 at which it fires in decisions k−30 … k−1 (S5 / S6 Easy BOMB logs);
  rate = firings per 1,000 alive decisions (M100 S3 Easy BOMB logs).
- **Selection basis** (common to all members, because C needs re-simulation ≤ 0.5M): coverage on M105 CP1 S5 + S6
  BOMB, lineage 48500 (16 episodes); rate on M100 final S3 Easy BOMB, lineage 48500, seeds 125000–125007 (8).
  All spent seeds, never counted again.
- Rule: eligible iff rate ≤ 2.0; highest coverage; ties → lower rate → A, B, C → smaller T; none eligible → stop,
  FALSIFIED at step 0. A / B on all spent logs = report only.

## C re-simulation (`step0/tti/`, `step0/subsample_budget.json`)
24 spent episodes re-simulated open-loop (executed movement + Bomb steps), 379,087 decisions (+ 12,697 for one
pipeline test of the same code on 126003 before the batch = **391,784 decisions**, ≤ 0.5M); **24/24 digest-equal**,
and at every decision the recomputed TTI of the policy's pick and of the shield's played action equal the committed
shield rows (**0 mismatches**), so C is computed from exactly what the policy and shield saw.
Local library 4894ae4c… (build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU.

## Selection (`step0/selection.json`) — basis: 41 life losses (stock > 0), 119,088 alive S3 decisions
| member | coverage | rate / 1,000 | member | coverage | rate | member | coverage | rate |
|---|---|---|---|---|---|---|---|---|
| A(2) | 0.390 | 6.42 | B(2) | 0.000 | 4.56 | C(2) | 0.878 | 87.9 |
| A(4) | 0.488 | 9.00 | B(4) | 0.000 | 4.64 | C(4) | 0.976 | 194.0 |
| A(6) | 0.512 | 11.65 | B(6) | 0.000 | 4.78 | C(6) | 0.976 | 282.2 |
| A(8) | 0.537 | 13.96 | B(8) | 0.000 | 4.90 | C(8) | 0.976 | 366.3 |
| A(10) | 0.659 | 15.92 | B(10) | 0.000 | 5.04 | C(10) | 1.000 | 446.5 |
M98 rule alone on the basis: coverage 0/41, raw rate 5.04. **No member has rate ≤ 2.0 → no choice → M108 stops:
FALSIFIED at step 0** (as preregistered by the brief and the declaration). No M108 episode was run; rule v2
(`tti_shield_bomb2.py`) and the driver (`m108_bomb2.py`) were written before the selection, are committed unused
(trigger unset, fails closed; not runner-allowlisted), and need a new brief + auditor before any use.

Report only (all spent logs, A / B; `report_full_spent_AB`): 258 S5/S6 life losses; A(2) 0.314 at 4.33 … A(10) 0.566
at 14.75; B(T) 0.000–0.004 at 1.96–2.33 (**B(2) has raw rate 1.96 ≤ 2.0 on the full M100 logs but covers 0/258**);
M98 alone 1/258 at 2.33.

## What this says (and one caveat the supervisor must weigh)
- The S30F TTI signal does see most Stage 5/6 deaths coming — but only through the policy's own pick (A) or any
  nearby direction (C), not through the fallback (B ≈ M98: 0 coverage). The action actually played is never predicted
  to be hit within 10 frames in the 30 decisions before a death (B: 0/41), i.e. the fatal hits are not predicted
  for the action played.
- The predicted-hit signal that does cover deaths fires 3–200× more often than the bound on ordinary Stage 3 play.
- **Caveat (rate definition):** "firings" was declared as raw firing decisions (consecutive decisions of one danger
  episode each count). On that definition even the M98 rule alone (5.04 on the basis) exceeds the bound, while the
  M98 rule's actual gated Bomb requests are 0.067 / 1,000. A POST-HOC, report-only count of rising-edge onsets
  (`step0/posthoc_onsets.json`; not used for any decision) gives A(2) 0.82, A(4) 1.86, A(6) 2.98, C(2) 8.74, M98 0.17
  per 1,000 — under an onset definition A(2) / A(4) would have been eligible (coverage 0.39 / 0.49). Whether a
  re-brief with an onset-rate bound is warranted is the supervisor's decision; these data are now seen, so any such
  selection would no longer be blind.
