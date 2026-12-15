# M142 — do the first Lunatic clears hold on fresh seeds? (lane B, eval only)

Brief `claude/taisei-rsi-worker-brief-20261215-b.md`, lane B section 2 (supervisor Cycle 100). Driver
`research/rsi/m142_lunatic_fresh.py` (thin wrapper over the pinned `m138_lunatic_rows.py` 6efd3484: rows, seeds, names only) +
`fresh_eval_common.py` (shared with M141) + `test_m142_lunatic_fresh.py` (6 tests). **Calibration task: it corrects the
scoreboard and is not itself a verified improvement.**

**Why.** M138's S2L is exactly at the 3/48 bar and S4L is one above it; lineage 48500 never cleared either.

**H142:** all three Lunatic rows keep a genuine clear rate ≥ 6/96 on fresh seeds.

## Design

Stacks as chosen by M138 CP1: **S2L and S4L = B89-COMBO, S3L = M121 ARM**. 32 fresh seeds × 3 lineages (48500 / 48600 /
48700) = 96 episodes per row, 288 in total; 20k cap, deterministic, wall mask on, Bombs allowed, Lunatic checked every step.
Seeds (lane B 180000–180999, scanned free): S2L 180000–180031, S4L 180100–180131, S3L 180200–180231. Pipelines 180990–180995
reserved by the brief, unused. No dev beyond the two step-0 identity re-runs, no sealed seed.

## Criteria (brief, verbatim; one checkpoint = final)

Per row, genuine clears of 96: **CONFIRMED** ≥ 6; **NOT CONFIRMED** ≤ 2; else **WEAK**. H142 SUPPORTED iff all three are
CONFIRMED; FALSIFIED iff any row is NOT CONFIRMED; else INDETERMINATE.

**Report:** per lineage clears, fresh vs dev rate with Wilson intervals, deaths, boss phase of deaths, Bombs, stock empty at
death. **Fallback:** a row that is not CONFIRMED is marked so on the scoreboard and is not used as a G2 milestone.

**Budget:** ≤ 3.6M decisions, hard 4.3M = checks 250,000 + 6 shards (48 episodes each) × 675,000; jobs ≤ 330 min. A shard's own
worst case is 960,720; M138 CP2 measured ≈ 10.4k decisions per episode (≈ 0.50M per shard). If a stop ever cut an episode the
task would be INCOMPLETE, never silently shortened.

**Limits.** 96 episodes per row share 32 seeds across 3 lineages, so they are not 96 independent draws. M138 itself is not
audited yet (audit 28).

## Step 0 checks — PASS (19,825 decisions ≤ 250,000; local 2 cores, pinned math env; library 19ad4ba8…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and model gates (6 candidates) OK; seed block 180000–180999 free (80,132 seed integers, 0 ledger
  hits). Committed M138 dev recount S2L 3, S4L 4, S3L 7 of 48.
- One identity per stack, exact on every field: B89-COMBO S2L 48600 / 42152 and M121 ARM S3L 48600 / 42152 vs the committed
  M138 CP2 episodes (incl. the comb record for S3L).

Run order: M142 is independent of M141 and runs while M141's CP1 is on the runners; no M141 CP1 output was known here.

## Preregistration

**T-20261128-455** (criteria above, committed and pushed before any M142 episode on a fresh seed). Specs: m142-cp1-20261215-a / -b
(shards 0–2 / 3–5 of 6, one job_id).

## CP1 (= final) — all three rows CONFIRMED → H142 SUPPORTED

Fan-out runs **49517487863 / 49517511896** (6 shards, 58.2–77.6 min: Xeon 8573C, 6975P-C ×4, EPYC 9V74); 288/288 rc 0, nothing
cut, **3,085,322 decisions**; `collect` → `cp1.json`; `recompute` reproduced; a separate raw recount (no driver import) gives the
same clears and means. All 37 reported clears are genuine. Measurement **T-20261128-458**, result **T-20261128-459**.

| row | stack | fresh clears of 96 (95 % Wilson) | dev clears of 48 (M138) | per lineage 48500 / 48600 / 48700 | distinct seeds | verdict |
|---|---|---|---|---|---|---|
| S2L | B89-COMBO | **8** = 8.3 % (4.3–15.6) | 3 = 6.3 % (2.1–16.8) | 1 / 5 / 2 | 8 | **CONFIRMED** |
| S4L | B89-COMBO | **18** = 18.8 % (12.2–27.7) | 4 = 8.3 % (3.3–19.6) | 0 / 7 / 11 | 15 | **CONFIRMED** |
| S3L | M121 ARM | **11** = 11.5 % (6.5–19.4) | 7 = 14.6 % (7.2–27.2) | 6 / 0 / 5 | 11 | **CONFIRMED** |

**Reading.**
- The first Lunatic clears hold. The dev worry was about S2L and S4L; S4L is clearly above its dev rate, S2L stays the thinnest
  row (two clears above the bar).
- The rows are lineage-dependent: 48500 never clears S4L (0/32 here, 0/24 in M138) and 48600 never clears S3L here (0/32, vs
  2/16 on dev). "The stack clears this row" is true for the three-lineage pool, not for every lineage.
- 96 episodes share 32 seeds across 3 lineages, so the Wilson intervals are somewhat too narrow.

Report only: deaths S2L 277, S4L 278, S3L 276; mean value 9,919.3 / 13,059.7 / 10,071.1. Life losses by boss phase: outside a
boss fight 86 / 96 / 159, in boss phase index 1 121 / 53 / 74, later phases 58 / 131 / 46, phase 0 12 / 0 / 5. Confirmed Bombs rule + learned +
both 33 + 235 + 2 / 70 + 467 + 4 / 134 + 351 + 10. Stock empty at the life loss 36/277, 121/280, 125/284. Override rate 5.3 / 7.5 / 7.7 %.

**Decisions M142: 3,105,147** (checks 19,825 + CP1 3,085,322) ≤ 3.6M. Calibration task: not itself a verified improvement. No
dev episode beyond the two identity re-runs; no sealed seed.
