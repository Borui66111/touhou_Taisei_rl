# M44 / E22c — TSKILL3 v1 inputs in the v3-m3 DAgger recipe (E22a)

Preregistration: ledger **T-20261128-155** (commit 0f003b6, brief 2026-11-30-g; carried over unchanged by brief 2026-11-30-h).
Result event: **T-20261128-161**. Lane B. Native run 2026-12-01 00:03–01:24 SGT (training + unmasked evals + cards 00:03–01:00;
budget-gated mask-on report until 01:24). Launched after 00:00 SGT 2026-12-01 as required.

## Design (as preregistered)
`e22a_v3m3_dagger.py` verbatim (E7 parents + Adam state, 6 x 25k beta = 0, E8 training-seed blocks, `e7_dagger.fit`,
v3-m3 labels = first argmax of `risk_aware_scores_geom(..., margin=3)`), with one change: the observation is
`tskill3_v1` (612 = TSKILL2 546 + 66, `obs_tskill3`, M34). The E7 parents are wrapped by `expand_input` (zero-init
new columns); the parent's Adam state is mapped onto the old parameters (MappedAdam), `w_new` starts with fresh Adam state.
Primary evaluation: 16 dev seeds 42152–42167, deterministic, **unmasked**, skills NONE, 10k cap (as E22a).
Mask-on 16-seed evaluation: report only (M42 INDETERMINATE), budget-gated last.

## Verdict: **H44 INDETERMINATE** (by the preregistered rule)

| parent | E22a (control) | E22c | change | seeds > E22a | deaths (16 ep.) | fatal outward-wall | Bombs |
|---|---|---|---|---|---|---|---|
| 48500 | 6508.19 | **9973.38** | +53.2% | 16/16 | 6 | 1 | 0 |
| 48600 | 7289.13 | **9968.94** | +36.8% | 16/16 | 7 | 0 | 0 |
| 48700 | 6482.56 | **9824.88** | +51.6% | 15/16 | 19 | **3** | 0 |

Mean paired change **+47.2%**, 3/3 improve, min +36.8% — every survival condition of SUPPORTED holds. SUPPORTED is
blocked only by the fatal-outward guardrail (≤ 1 per 16 unmasked episodes) on 48700 (3). Not FALSIFIED (mean > 0).
This is the same guardrail that blocked H38 (E22a-48600 had 3).

Episodes hit the 10k evaluation cap alive on 16 / 16 / 14 seeds (timeouts, not clears: Stage 1 is ~12k frames, so the
10k cap rules out clears; won = 0). The E2 teacher (T-66) is beaten on 16 / 16 / 15 seeds; the v3-m3 teacher at a 20k
cap (M37) on 0 (it clears Stage 1). Every per-seed result is above the E8 child (report-only E22a-style rule vs E8
children: +92.8 / +79.7 / +82.2%).

## Validity
- **Iteration-0 identity (inside the run, before training): PASS 3/3** — the first 25,000 decisions per parent equal
  E22a/E8's committed iteration-0 rollouts on every key (step rows incl. digests, executed-teacher agreement, episodes,
  histograms), i.e. zero-init columns leave the policy unchanged (`it0check/it0check.json`).
- Prep identity checks (committed at 0f003b6, `../e22c_tskill3_dagger_precheck_20261130/`): wrapped parent = 546 net;
  MappedAdam fit with zero new features bit-identical; committed E22a model through the e22c eval child reproduces
  E22a's committed trace/report/steps on 42152.
- TSKILL3 cache misses 0 / 150,000 feature calls per candidate. 0 failed jobs.
- `python research/rsi/e22c_tskill3_dagger.py recompute research/rsi/evidence/e22c_tskill3_dagger_20261201` →
  result reproduced, 3 cards reproduced, 0 manifest mismatches (also a CI test).

## Report only
- Mechanism: ||W_new|| (Frobenius) 14.8 / 14.2 / 14.9 vs ||W_old|| ~52; new columns carry ~5% of first-layer
  pre-activation variance (pre-hit 0.053 / 0.063 / 0.054). Grad x input saliency share on 1,000 pre-hit buffer
  states: base 546 ≈ 0.87–0.89, walls ≈ 0.04–0.05, items 0.03–0.05, TTI 0.02–0.025, density/velocity < 0.01.
- Training accuracy on v3-m3 labels, iteration 5: 0.847 / 0.853 / 0.837 (E22a 0.841 / 0.838 / 0.850).
- Own-state agreement with v3-m3 0.61 / 0.60 / 0.57 (E2 0.57 / 0.54 / 0.53); student stay share 0.67 / 0.70 / 0.71.
- Gate v2 (E2 shadow) FAIL 3/3 on unjustified stay (0.065 / 0.088 / 0.071; 48600/48700 also stay excess > 0.2);
  per M33 the v2 flag has no oracle precision.
- Cards (DATASET_CARD.json per candidate; QA-12 collapsed fields present): v3-m3 label stay share 0.51 / 0.50 / 0.51;
  collapsed near-tie gap < 0.01 ≈ 1.0%.
- **Mask-on report (incomplete, budget-gated; `maskon_report_only` is null in result.json because fewer than 16 seeds
  ran).** Post-hoc summary from the committed mask-on files (not part of result.json): seeds run 14 / 12 / 13; mean alive
  9964.5 / 9964.5 / 9929.0 vs unmasked on the same seeds 9974.6 / 9970.4 / 9811.8; deaths 7 / 6 / 13; mask intervention
  0.0016 / 0.0022 / 0.0011; Bombs 0.
- M48: Stage 1 NEGLIGIBLE (0 / 13,031) — the NOMOVE velocity export gap does not affect this Stage 1 result.
  QA-13 (laser TTI radius = visual width) is irrelevant on Stage 1 (no lasers).

## Decisions
Per candidate (it0 identity check 25,000; train 150,000; eval 160,000 /
160,000 / 158,468; card sample 124,355 / 140,221 / 127,016; mask-on 140,000 / 120,000 / 130,000):
**599,355 / 595,221 / 590,484 = 1,785,060** (hard stop 600k per candidate, 1.8M total; the mask-on report is gated on
the remaining budget, which is why it is incomplete). No engineering decisions this run. SGT-day 2026-12-01.
Library sha256 6562e292…, nothreads shim a8e7beee…, torch 2.9.1+cu128 CPU, 2 cores.

## Files
`result.json`, `run_meta.json`, `maskon_meta.json`, `compaction.json`, `it0check/`, per candidate `model.pt` (not
promoted), `train.jsonl`, `train.stdout.txt`, `t3_config.json`, `mechanism.json`, `steps/` (training step logs),
`aggregate_labels.npz`, `DATASET_CARD.json`, `card_sample/`, 16 unmasked eval `*.report/trace/steps.jsonl.gz`,
`maskon/` (partial), `SHA256SUMS`. 147 MB (10k-frame episodes make the traces larger than E22a's).
