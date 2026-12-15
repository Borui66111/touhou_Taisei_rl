# M138 — first capabilities on Lunatic Stages 2 / 4 / 3 (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261215.md`, lane B, M138 (supervisor Cycle 99). Driver
`research/rsi/m138_lunatic_rows.py` (thin wrapper over the pinned `m136_new_rows.py` 7da7ab59) +
`research/rsi/test_m138_lunatic_rows.py` (11 tests).

**H138:** at least one never-evaluated Lunatic row among S2L, S4L, S3L (20k; with skills = Bombs) has a first capability
(≥ 3/48 genuine dev clears) with one of the two pinned stacks.

## Stacks (unchanged, pinned; no training; deterministic, wall mask on; lineages 48500 / 48600 / 48700)

- **K1 = B89-COMBO** (`b89`, cand `m106_bomb_of_<p>`): pinned m112 4f580ac7 child, exactly M136's K1.
- **K2 = M121 ARM** (`comb`, cand `m136_comb_of_<p>`): pinned m121 4c46d14c + tti_fork_comb 6711c4e3, exactly M136's K2.

The wrapper only rebinds M136's module names (rows, seeds, jobs, out dir, task ID, budget lines, identities, seed scan,
verdict roll-up), then runs M136's own `bind()`, which snapshot-restores M112's namespace. The episode child, runner,
loader, checks, collect and recompute are M136's code. No pinned file is edited.

## Rows and seeds (lane B block 167000–167999)

| row | stage | difficulty | cap | val seeds (× 3 lineages × 2 stacks) | pipeline (48600, both stacks) |
|---|---|---|---|---|---|
| S2L | 2 | Lunatic (4) | 20k | 167000–167007 | 167990 |
| S4L | 4 | Lunatic (4) | 20k | 167100–167107 | 167991 |
| S3L | 3 | Lunatic (4) | 20k | 167200–167207 | 167992 |

The brief reserves pipelines 167990–167995; one seed per row serves both stacks (as M136), so 167993–167995 stay unused.
Dev 42152–42167 only in CP2, only on rows opened at CP1, chosen stack only. Identity-only groups S1L (K1) and S5E (K2).
Sealed never.

Seed scan: 0 evidence hits, 0 ledger seed-key hits. One ledger text hit is excused and disclosed: T-20261128-83
`metrics.decisions_per_candidate.v1_48900` = 167508 (a decision count, not a seed; 167508 is not used here).

## Criteria (brief, verbatim in substance)

**Genuine** = cleared AND m97obs final stage_clear 1, game_over 0, practice_mode 0, continues_used 0, logical_frame < cap,
invulnerable_unexplained_alive_frames 0; plus difficulty values == [4] and stage values == [stage] at reset and every
step, and final stage_id == stage. Value = cap if cleared else alive frames.

**CP1 (val, both stacks, 144 eps):** per row the chosen stack = more genuine val clears (tie → higher mean value; tie →
K1). A row **OPENS** iff the chosen stack has ≥ 1/24 genuine val clears; else the row is **FALSIFIED**. Self-continue to
CP2 iff ≥ 1 row opens and every reported clear (both stacks) is genuine; otherwise END and wake the supervisor. The stack
choice is written into the CP1 measurement before any dev episode.

**CP2 (dev, chosen stack only, open rows only, 48 eps per row):** per row **SUPPORTED** iff ≥ 3/48 genuine dev clears AND
every reported clear genuine AND the lowest-seed clear replays open-loop digest-equal; **FALSIFIED** iff ≤ 2/48; otherwise
INDETERMINATE. **H138 SUPPORTED iff any row SUPPORTED**; FALSIFIED iff every row FALSIFIED (also if no row opens at CP1);
else INDETERMINATE.

**Budget:** ≤ 4.5M decisions, hard 5.4M; checks ≤ 350,000; CP1 3 jobs × 960,720 (48 eps, = worst case); CP2 launched only
if used + 3 × per-job stop + replay reserve ≤ 5.4M and each lineage's projection (2 × its CP1 decisions on the chosen
pairs × 1.05) ≤ the per-job stop. Jobs ≤ 330 min. A runner job that fails before any episode may be relaunched unchanged
from a separate spec, disclosed.

## Step 0 checks — PASS (124,396 decisions ≤ 350,000; local 2 cores, pinned math env ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41; library b24fcb6b…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

`checks/checks.json`:
- Pins match; model gates OK for all 6 candidates; committed runner manifests intact (M113 CP2 cp2-48600, M121 CP2
  cp2-48600); seed block 167000–167999 free (76,321 seed integers in 91,433 files; one excused number, above).
- **K1 identity exact on every field** vs committed M113 CP2 B89 S1L 48600 / 42152 (no fork record).
- **K2 identity exact on every field** vs committed M121 CP2 ARM S5E 48600 / 42152, incl. the comb record.
- Pipelines (lineage 48600; never counted): stage + Lunatic [4] at reset and every step, learned trace check, cap, K2 comb
  record + sync checks OK on all 6. Confirmed Bombs: rule 4, learned 23.

  | row | K1 frames / cleared / deaths / Bombs | K2 frames / cleared / deaths / Bombs |
  |---|---|---|
  | S2L 167990 | 9,111 / no / 3 / 4 | 14,670 / **yes (genuine)** / 2 / 4 |
  | S4L 167991 | 6,712 / no / 3 / 4 | 13,266 / no / 4 / 7 |
  | S3L 167992 | 8,960 / no / 3 / 5 | 6,882 / no / 3 / 3 |

- Open-loop replays of the three K2 pipeline episodes digest-equal 3/3.

The pipeline seeds were seen before the preregistration; they are outside every criterion and changed nothing in the brief's
design or thresholds.

## Preregistration

**T-20261128-445 @ 1d31acf4** (criteria above, verbatim from the brief). Spec m138-cp1-20261215 @ 90b87e71.

## CP1 — S2L, S4L, S3L all OPEN; self-continue to CP2

Fan-out run **49462516451** (cp1-48500 Xeon 6975P-C 62.9 min, cp1-48600 EPYC 9V45 58.5 min, cp1-48700 Xeon 6975P-C
56.7 min); 144/144 rc 0, nothing cut, **1,497,163 decisions**; `collect` → `cp1.json`; `recompute --cp cp1` reproduced; a
separate raw recount (per-episode report + m97obs finals) gives the same clears and means.

| row (24 val eps per stack) | K1 B89-COMBO clears / mean | K2 M121 ARM clears / mean | chosen | verdict |
|---|---|---|---|---|
| S2L | 3 / **10,980.75** | 3 / 8,829.29 | **K1** (tie on clears → higher mean) | **OPEN** |
| S4L | **6** / 13,100.46 | 5 / 13,496.04 | **K1** (more clears) | **OPEN** |
| S3L | 0 / 8,278.96 | **4** / 10,281.71 | **K2** | **OPEN** |

All 21 reported clears genuine (stage + Lunatic at every step). Stack choice fixed here and in the CP1 measurement.
Per-lineage genuine val clears (48500 / 48600 / 48700): S2L K1 0 / 3 / 0, K2 0 / 3 / 0; S4L K1 0 / 3 / 3, K2 3 / 0 / 2;
S3L K1 0 / 0 / 0, K2 2 / 2 / 0. The S2L clears of both stacks come from lineage 48600 only.

Report only: deaths K1 / K2 S2L 68 / 68, S4L 67 / 69, S3L 72 / 68; confirmed Bombs rule + learned + both: S2L 5 + 53 + 0 vs
8 + 36 + 0, S4L 19 + 113 + 1 vs 48 + 98 + 0, S3L 19 + 92 + 1 vs 38 + 89 + 3; override rate S2L 5.6 / 5.8 %, S4L 7.8 /
7.5 %, S3L 6.2 / 7.1 %; stock empty at the life loss S2L 5/68 vs 7/68, S4L 32/67 vs 36/70, S3L 22/74 vs 32/70.

`cp2-launch`: used 1,621,559 (checks 124,396 + CP1 1,497,163); pairs per job S2L K1 + S4L K1 + S3L K2 (48 dev episodes);
per-job stop **960,720** (= worst); projections 525,823 / 615,306 / 501,854 ≤ stop → ok.

CP1 measurement **T-20261128-448 @ 63751145** (succeeded). Spec m138-cp2-20261215 @ eac17dbf.

## CP2 — S2L, S4L, S3L SUPPORTED → H138 SUPPORTED (first capabilities on Stages 2, 4 and 3 Lunatic)

Fan-out run **49472815126** (cp2-48500 EPYC 9V45 45.8 min, cp2-48600 EPYC 7763 81.7 min, cp2-48700 EPYC 9V74 60.8 min);
144/144 rc 0, nothing cut, manifests checked, **1,501,779 decisions**; `collect --cp cp2` (replays 48,962 decisions) →
`cp2.json`; `recompute --cp cp2` reproduced; a separate raw recount gives the same clears and means.

| row (20k, 48 dev eps) | stack (from CP1) | genuine dev clears | 95 % Wilson | per lineage 48500 / 48600 / 48700 | mean value | lowest-seed clear replay | verdict |
|---|---|---|---|---|---|---|---|
| S2L | K1 B89-COMBO | **3** (≥ 3) | 2.1–16.8 % | 0 / 2 / 1 | 9,581.54 | 42153 / 48700 digest-equal ✔ | **SUPPORTED** |
| S4L | K1 B89-COMBO | **4** (≥ 3) | 3.3–19.6 % | 0 / 3 / 1 | 11,818.23 | 42155 / 48700 digest-equal ✔ | **SUPPORTED** |
| S3L | K2 M121 ARM | **7** (≥ 3) | 7.2–27.2 % | 3 / 2 / 2 | 10,569.96 | 42153 / 48500 digest-equal ✔ | **SUPPORTED** |

All 14 reported dev clears genuine. **H138 SUPPORTED** (claims per row).

**How strong this is.** The bar is a first-capability bar, not a competence bar. S2L passes with exactly the minimum (3/48)
and S4L with one to spare; one fewer S2L clear would have been FALSIFIED. Lineage 48500 never clears S2L or S4L with K1, on
val or dev. S3L is the firmest row: all three lineages clear it.

Report only: deaths S2L 140, S4L 143, S3L 137; confirmed Bombs rule + learned + both: S2L 8 + 104 + 0, S4L 33 + 241 + 2, S3L
58 + 205 + 6; override rate 5.3 / 7.4 / 7.6 %; Bomb stock empty at the life loss S2L 16/140, S4L 68/143, S3L 66/138; life
losses by boss phase: S2L 67/140 in phase 1 and 43 outside a boss fight; S4L 62 outside, 30 / 32 in phases 1 / 2; S3L 70
outside, 38 in phase 1. The unchosen stacks' numbers exist on val only (see CP1).

**Decisions M138: 3,172,300** (checks 124,396 + CP1 1,497,163 + CP2 1,501,779 + replays 48,962) ≤ 4.5M budget.

Limits: dev seeds 42152–42167 only; the stack per row was chosen on 24 val episodes (S2L by the mean-value tie-break, S4L by
one clear); K1 and K2 differ in model, learned Bomb head and fork, so this is not an ablation. Bombs are part of both stacks.
The m138 wrapper needs the auditor (LIGHT) before any row counts; G2 / G4 use is the supervisor's call. No sealed seed was
touched.
