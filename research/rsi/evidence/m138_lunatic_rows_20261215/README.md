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
