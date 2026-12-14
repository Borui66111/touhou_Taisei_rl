# M136 — first capabilities on never-evaluated rows S2H / S4H / S5N + the S1H dev row (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261214-f.md`, lane B, M136 (supervisor Cycle 95). Driver
`research/rsi/m136_new_rows.py` (thin wrapper) + `research/rsi/test_m136_new_rows.py` (18 tests).

**H136:** the existing verified stacks already clear stage/difficulty rows that were never evaluated: Stage 2 Hard,
Stage 4 Hard, Stage 5 Normal (first capability = ≥ 3/48 genuine dev clears), and the with-Bombs stack beats the Stage 1
Hard dev row (best dev today: learned-only HN-107 26/48, M110). Claims are per row.

## Stacks (both unchanged and pinned; no training; deterministic, wall mask on; lineages 48500 / 48600 / 48700)

| stack | cand | model | harness |
|---|---|---|---|
| K1 = B89-COMBO (`b89`) | `m106_bomb_of_<p>` | M106 ARM-B index-89 (sha pinned in M112 AND the M106 runner manifest) | M112's B89 child exactly as in M113 / M117: S30F (v1 fork) + pinned M98 rule + M112 learned-request layer (own skill head unforced) |
| K2 = M121 ARM (`comb`) | `m136_comb_of_<p>` | LATE-107 (M115 pinned sha AND M111 runner manifest) | M121's ARM child exactly as in M121 / M132: M112 learned layer + `m121.install_comb(prefix, True)` (S30F on `tti_fork_comb`) + pinned M98 rule |

Both run through the pinned M112 harness (M98 child → M93 child, M97 observer, M104 stage observer, M105 30k rebinds).
M121 rebinds M112 at import; M136 snapshots M112's namespace first and restores it before its own bind (M123 / M132
pattern). No pinned file is edited: m112 4f580ac7, m115 6ac5d535, m121 4c46d14c, tti_fork_comb 6711c4e3, tti_fork2
3e2597d1, tti_fork_tele 93599bb2, m113 11552eb2, m117 af9fcfd1, m132 22fe5a86, m98 f40ef906, tti_shield_bomb c3c14a5b,
tti_shield_ext 4690b012, oracle_lookahead 558d2791.

## Rows and seeds (lane B block 166000–166999; scanned free before the preregistration)

| row | stage | difficulty | cap | val seeds (× 3 lineages × 2 stacks) | pipeline (48600, both stacks) |
|---|---|---|---|---|---|
| S2H | 2 | Hard (3) | 20k | 166000–166007 | 166990 |
| S4H | 4 | Hard (3) | 20k | 166100–166107 | 166991 |
| S5N | 5 | Normal (2) | 30k | 166200–166207 | 166992 |
| S1H | 1 | Hard (3) | 20k | 166300–166307 | 166993 |

Value = cap if genuinely cleared else alive frames. Dev 42152–42167 only in CP2, only on rows opened at CP1, chosen
stack only. Identity-only groups S4N (K1) and S5E (K2) with no seeds. Sealed never.

Seed scan: 0 evidence hits in 73,103 seed integers, 0 ledger seed-key hits. One ledger text hit is excused and disclosed:
T-20261128-295 `metrics.train_s3_decisions_k_ge_10000` = 166704 (a decision count, not a seed; 166704 is not used).

## Criteria (brief 2026-12-14-f, verbatim in substance)

**Genuine** = cleared AND m97obs final stage_clear 1, game_over 0, practice_mode 0, continues_used 0, logical_frame < cap,
invulnerable_unexplained_alive_frames 0 (M112's genuine / M105 genuine30), AND difficulty values == [d] and stage values
== [stage] at reset and every step, final stage_id == stage (M104).

**CP1 (val; 192 eps; both stacks).** Per row, **chosen stack** = more genuine val clears; tie → higher mean value; tie
again → K1. A row **OPENS** iff: S2H / S4H / S5N: chosen-stack genuine val clears ≥ 1 of 24; S1H: chosen-stack genuine
val clears ≥ 14 of 24. A row with 0 val clears in both stacks (S1H: < 10) is closed → **FALSIFIED for that row**. Rows in
between (S1H 10–13) are **INDETERMINATE** and stop. Self-continue to CP2 iff ≥ 1 row opens and all reported clears are
genuine (else stop and wake the supervisor). The stack choice is fixed from val and written into the CP1 measurement
(`metrics.cp2_rows`, `metrics.chosen_stack`) before any dev episode.
- Disclosed reading: an INDETERMINATE row also stops the session at CP1 (brief: "INDETERMINATE and stop"; "wake the
  supervisor at CP1 if any row is INDETERMINATE"). The CP1 measurement is then review_required, and CP2 for the open
  rows opens only through an experiment_plan "M136 Amendment A" citing it (criteria unchanged).

**CP2 (dev 42152–42167 × 3; chosen stack only; open rows only; 48 eps per row).**
- S2H / S4H / S5N: **SUPPORTED (first capability on the row)** iff ≥ 3/48 genuine dev clears AND the lowest-seed clear
  (ties: lowest lineage) replays open-loop digest-equal AND every reported clear is genuine. **FALSIFIED** iff ≤ 2/48.
- S1H: **SUPPORTED** iff ≥ 29/48 genuine dev clears AND replay digest-equal AND all genuine; **FALSIFIED** iff ≤ 26/48.
- Otherwise INDETERMINATE. **H136 SUPPORTED iff any row SUPPORTED**; FALSIFIED iff every row FALSIFIED; else
  INDETERMINATE.
- Report: deaths, Bombs (rule / learned / both), stock at death and boss phase of life losses, per-lineage clears, the
  other stack's val numbers, override rate, comb-record shares.

**Budget:** ≤ 6.0M decisions, hard stop 7.2M; checks ≤ 350,000; CP1 3 jobs × 1,441,000 (64 eps worst 1,440,960); CP2
launched only if used + 3 × per-job stop + replay reserve (one worst episode per open row) ≤ 7.2M, per-job stop = min(job
worst, (7.2M − used − reserve) // 3) AND each lineage's projection 2 × (its CP1 decisions on the CP2 (row, stack) pairs) ×
1.05 ≤ the per-job stop (`cp2-launch`); else stop for the supervisor. Jobs ≤ 330 min.

## Step 0 checks — PASS (178,592 decisions ≤ 350,000; local 2 cores, pinned math env ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41; library 1b727109…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13)

`checks/checks.json`:
- Pins all match; model gates OK for all 6 candidates; committed runner manifests intact (M113 CP2 cp2-48600, M121 CP2
  cp2-48600); seed block 166000–166999 free.
- **K1 identity exact on every field** vs committed M113 CP2 B89 S4N 48600 / 42152 (report, decisions, value, cap,
  seed, stage, model sha, difficulty, guard rows, overrides, fallbacks, mechanism, trace, shield, Bomb / learned / M97 /
  stage records; no fork record): clear, 16,071 frames, 3 Bombs.
- **K2 identity exact on every field** vs committed M121 CP2 ARM S5E 48600 / 42152, incl. the comb record: clear, 17,129
  frames (30k cap), 6 Bombs.
- Pipelines (lineage 48600; never counted): stage + difficulty at every step, learned trace check, cap, and for K2 the
  comb record + v1 recompute sync checks — all OK on all 8 episodes. Pooled confirmed Bombs: rule 10, learned 16.

  | row | K1 frames / cleared / deaths / Bombs | K2 frames / cleared / deaths / Bombs |
  |---|---|---|
  | S2H 166990 | 5,104 / no / 3 / 0 | 10,681 / no / 3 / 2 |
  | S4H 166991 | 17,009 / **yes (genuine)** / 2 / 3 | 8,706 / no / 3 / 4 |
  | S5N 166992 | 12,438 / no / 3 / 5 | 17,069 / no / 3 / 5 |
  | S1H 166993 | 12,321 / **yes (genuine)** / 1 / 4 | 12,804 / **yes (genuine)** / 1 / 3 |

- Open-loop replays of the four K2 pipeline episodes digest-equal 4/4 (K1 uses the same `m112.cmd_replay`; the CP2
  replay re-checks the chosen stack).

## Preregistration

**T-20261128-435 @ 4fe15e82** (criteria above, verbatim from the brief). Spec m136-cp1-20261214 @ d84c1b4d.

## CP1 — S2H, S4H, S1H OPEN; S5N FALSIFIED (closed); self-continue to CP2

Fan-out run **49203477006** (cp1-48500 Xeon Platinum 8573C 55.2 min, cp1-48600 Xeon 6975P-C 62.7 min, cp1-48700 AMD
EPYC 7763 80.1 min); 192/192 rc 0, nothing cut, **2,353,574 decisions**; `collect` → `cp1.json`; `recompute --cp cp1`
reproduced.

| row | K1 B89-COMBO clears / mean | K2 M121 ARM clears / mean | chosen | chosen clears | verdict |
|---|---|---|---|---|---|
| S2H (20k) | **8** / 13,286.71 | 6 / 10,080.29 | **K1** | 8/24 (≥ 1) | **OPEN** |
| S4H (20k) | 11 / 15,699.21 | 11 / **16,316.83** | **K2** (tie on clears → higher mean) | 11/24 (≥ 1) | **OPEN** |
| S5N (30k) | 0 / 11,089.92 | 0 / 11,149.00 | K2 (report) | 0 | **FALSIFIED** (0 in both) |
| S1H (20k) | 23 / 19,646.46 | **24** / 20,000.00 | **K2** | 24/24 (≥ 14) | **OPEN** |

All 83 reported clears genuine; no INDETERMINATE row → **OPEN_CP2** (self-continue). Stack choice fixed here and in the
CP1 measurement: S2H → K1, S4H → K2, S1H → K2.

Per-lineage genuine val clears (48500 / 48600 / 48700): S2H K1 0 / 6 / 2, K2 1 / 4 / 1; S4H K1 2 / 6 / 3, K2 3 / 6 / 2;
S1H K1 8 / 8 / 7, K2 8 / 8 / 8; S5N 0 everywhere.

Report only: deaths K1 / K2 S2H 62 / 63, S4H 58 / 59, S5N 73 / 75, S1H 26 / 19; confirmed Bombs rule + learned + both:
S2H K1 8 + 42 + 0 vs K2 2 + 35 + 0; S4H 16 + 98 + 0 vs 41 + 83 + 0; S5N 38 + 73 + 6 vs 68 + 43 + 10; S1H 22 + 24 + 0 vs
49 + 23 + 1; override rate S2H 4.2 / 4.9 %, S4H 6.5 / 5.8 %, S5N 6.9 / 10.0 %, S1H 2.2 / 2.9 %. S5N furthest boss phase
index 6 in both stacks; no S5N episode alive at the 30k cap.

`cp2-launch`: used 2,532,166 (checks 178,592 + CP1 2,353,574); pairs per job = S2H K1 + S4H K2 + S1H K2 (48 dev
episodes); per-job stop **960,720** (= job worst; 7.2M − used − reserve 60,045 allows more); projections 608,723 /
710,390 / 651,332 ≤ stop → ok.

CP1 measurement **T-20261128-439 @ 64e44407** (succeeded). Spec m136-cp2-20261214 @ 44b0bfd4.

## CP2 — S2H, S4H, S1H SUPPORTED → H136 SUPPORTED (first capabilities on Stage 2 Hard and Stage 4 Hard)

Fan-out run **49215214174** (cp2-48500 AMD EPYC 9V74 52.7 min, cp2-48600 AMD EPYC 7763 71.0 min). Its cp2-48700 job
failed in the runner's apt setup (packages.microsoft.com InRelease 403) **before any episode** (0 decisions, no outputs);
it was relaunched unchanged (same job_id, name, args, per-job stop) by spec `m136-cp2-20261214-relaunch-48700.json` @
e07159ca → run **49216524594** (cp2-48700 Intel Xeon 6975P-C 50.0 min). 144/144 rc 0, nothing cut, manifests checked,
**1,814,449 decisions**; `collect --cp cp2` (replays 44,627 decisions) → `cp2.json`; `recompute --cp cp2` reproduced.

| row | stack (from CP1) | genuine dev clears / 48 | per lineage 48500 / 48600 / 48700 | mean value | lowest-seed clear replay | verdict |
|---|---|---|---|---|---|---|
| S2H (20k) | K1 B89-COMBO | **21** (≥ 3) | 4 / 12 / 5 | 14,684.65 | 42153 / 48600 digest-equal ✔ | **SUPPORTED — first Stage 2 Hard capability** |
| S4H (20k) | K2 M121 ARM | **7** (≥ 3) | 2 / 4 / 1 | 12,929.19 | 42152 / 48600 digest-equal ✔ | **SUPPORTED — first Stage 4 Hard capability** |
| S1H (20k) | K2 M121 ARM | **45** (≥ 29) | 16 / 15 / 14 | 19,398.21 | 42152 / 48500 digest-equal ✔ | **SUPPORTED** (vs best dev today 26/48, learned-only HN-107) |
| S5N (30k) | — | — | — | — | — | FALSIFIED at CP1 (0 val clears in both stacks) |

All 73 reported dev clears genuine (M97 checks, stage + difficulty every step). **H136 SUPPORTED** (claims per row:
S2H, S4H, S1H SUPPORTED; S5N FALSIFIED).

Report only: deaths S2H 116, S4H 135, S1H 44; confirmed Bombs rule + learned + both: S2H 8 + 82 + 0, S4H 68 + 161 + 0,
S1H 91 + 38 + 0; override rate S2H 4.4 %, S4H 5.2 %, S1H 2.9 %; Bomb stock empty at the life loss: S2H 9/116, S4H 55/137,
S1H 9/44; life losses outside a boss fight S2H 26, S4H 47, S1H 13. Other stack's val numbers: see CP1.

**Decisions M136: 4,391,242** (checks 178,592 + CP1 2,353,574 + CP2 1,814,449 + replays 44,627) ≤ 6.0M budget.

Limits: dev seeds 42152–42167 only; a stack choice per row (model, learned Bomb head and fork differ between K1 and K2),
not an ablation. The m136 wrapper needs the auditor (LIGHT) before any row counts; a new-row capability is a G2
milestone candidate (SEALED-4 / G4 video are the supervisor's call; no sealed seed was touched).
