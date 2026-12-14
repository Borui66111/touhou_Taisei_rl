# M137 — frontier stack (M121 ARM) vs B89-COMBO on S1L / S4N / S3H (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261214-g.md`, lane A (supervisor Cycle 96; dispatched Cycle 97). Driver
`research/rsi/m137_frontier_b89_rows.py` (sha256 0312b215…) + `test_m137_frontier_b89_rows.py` (22 tests).

## Arms

- **REF = B89-COMBO**: the pinned M112 B89 child exactly as in M113 / M117: cand `m106_bomb_of_<p>` (M106 ARM-B
  index-89; sha pinned in M112 AND the M106 runner manifest) + S30F v1 fork + pinned M98 rule + M112 learned-request
  layer. No fork wrapper.
- **ARM = M121 ARM** (as in M121 / M132 / M136 K2): cand `m137_comb_of_<p>` → LATE-107 model (M115 pinned sha AND the
  M111 runner manifest) + M112 learned layer + `m121_combined_fork.install_comb` (pins m121 4c46d14c, tti_fork_comb
  6711c4e3, tti_fork2 3e2597d1, tti_fork_tele 93599bb2).
- Lineages 48500 / 48600 / 48700. Thin wrapper: M112's namespace is snapshotted at import and restored after the
  M113 / M117 / M121 imports (M123 / M132 / M136 pattern). No pinned file edited.

## Rows and seeds

| row | stage | difficulty | cap | val seeds | pipeline |
|---|---|---|---|---|---|
| s1l | 1 | Lunatic (4) | 20k | 158000–158007 | 158990 |
| s4n | 4 | Normal (2) | 20k | 158100–158107 | 158991 |
| s3h | 3 | Hard (3) | 20k | 158200–158207 | 158992 |

× 3 lineages × 2 arms = 144 CP1 episodes. Dev 42152–42167 only in CP2 (ARM only, open rows). REF dev = the committed
M113 CP2 (S1L, S4N) and M117 CP2 (S3H) B89 files (recount 40 / 39 / 8). No sealed seed.

## Step 0 checks — PASS (138,233 decisions; local 2 cores, pinned math env)

- Environment: library cef36de2… (build_rebuilt_sim.sh + shared SDL3), `validate_rebuilt_sim` PASS, torch 2.9.1+cu128
  CPU, Python 3.13.18; ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41.
- Pins + 6 model gates OK; committed manifests M113 / M117 / M121 CP2 cp2-48600 intact.
- **Seed block 158000–158999 free** (73,927 seed integers scanned; 0 ledger text hits). Disclosed: the brief's known
  non-seed hit T-20261128-339 `metrics.cp2_job_hard_stop` = 1580000 is 7 digits, which the 6-digit-bounded text pattern
  does not match, so no excuse entry was needed.
- **REF dev recount 40 / 39 / 8** (S1L / S4N / S3H) = brief.
- **REF identity exact on every field** (report, decisions, value, cap, seed, stage, model sha, difficulty, guard rows,
  overrides, fallbacks, mechanism, trace, shield, Bomb / learned / M97 / stage records; no fork record) vs committed
  B89 dev 48600 / 42152: S1L (M113 CP2, 12,848 frames, clear), S4N (M113 CP2, 16,071, clear), S3H (M117 CP2, 17,305,
  clear).
- **ARM identity exact on every field incl. the comb record** vs committed M121 CP2 ARM S3N 48600 / 42152 (16,373
  frames, clear).
- ARM pipelines (lineage 48600): S1L 158990 genuine clear (13,127 frames, 1 death, 3 Bombs), S4N 158991 genuine clear
  (18,133, 1 death, 3 Bombs), S3H 158992 game over at 6,558 frames (3 deaths, 1 Bomb). Stage + difficulty at every step,
  learned trace check, comb record + v1 sync checks all OK; confirmed Bombs rule 5 / learned 2.
- Open-loop replays of the three pipeline episodes digest-equal 3/3.

## Preregistration (criteria = brief 2026-12-14-g, M137, verbatim)

**H137.** The M121 ARM stack beats B89-COMBO on S1L, S4N and S3H (20k; with skills = Bombs). Claims are per row.

Value = 20,000 on a genuine clear else alive frames. Genuine = cleared AND m97obs final stage_clear 1, game_over 0,
practice_mode 0, continues_used 0, logical_frame < cap, invulnerable_unexplained_alive_frames 0 (+ difficulty / stage
values == [d] / [stage] at every step, final stage_id).

**CP1 (val, both arms, 144 eps), per row** (ratio = sum ARM value / sum REF value over the row's 24 pairs):
- **OPEN** iff ratio ≥ 1.04 AND ARM genuine clears ≥ REF clears.
- **INDETERMINATE** (row stops) iff not open AND ratio ≥ 1.00 AND ARM clears ≥ REF − 1.
- **FALSIFIED** (row) iff ratio < 1.00 OR ARM clears ≤ REF − 2.
- Self-continue to CP2 iff ≥ 1 row OPEN and every reported clear (both arms) is genuine; otherwise END and wake the
  supervisor.

**CP2 (dev; ARM only; open rows only; 48 eps per row; REF = committed B89 dev after the identity gate):**
- Per row **SUPPORTED** iff ARM genuine clears ≥ REF + 3 (S1L ≥ 43, S4N ≥ 42, S3H ≥ 11) AND value ratio ≥ 1.02 AND
  every reported ARM clear genuine AND the lowest-seed ARM clear replays open-loop digest-equal.
- Per row **FALSIFIED** iff ARM clears < REF OR ratio < 0.98. Otherwise INDETERMINATE.
- **H137 SUPPORTED iff any row SUPPORTED.**

Disclosed readings (fixed now, before any val episode):
1. "Every reported ARM clear genuine" at CP2 is taken over all CP2 ARM episodes (stricter than per row).
2. H137 over rows: SUPPORTED iff any row SUPPORTED; FALSIFIED iff every row FALSIFIED, and also when no row opens at
   CP1 (brief fallback "no row opens → H137 FALSIFIED (per row as above)"; per-row verdicts kept); else INDETERMINATE.
3. CP2 gate: the first M137 CP1 measurement event with status `succeeded` (preregistered self-continue) or followed by
   an experiment_plan "M137 Amendment A" citing it; its `cp2_rows`.

Report only: deaths, Bombs (rule / learned / both, confirmed), stock empty at death, boss phase of life losses,
override rate, per-lineage clears, comb-record shares; ARM dev vs M123 dev (comb inside B89: S1L 38, S4N 32, S3H 11)
side by side.

**Budget:** ≤ 5.0M decisions, hard stop 6.0M; jobs ≤ 330 min; ≤ 2 worker runs. CP1: 3 runner jobs × hard stop
961,000 (48 eps worst 960,720). CP2 launched only if used + 3 × per-job stop + replay reserve (one worst episode per
open row) ≤ 6.0M, per-job stop = min(job worst, (6.0M − used − reserve) // 3), and each lineage's projection 2 × (its
ARM CP1 decisions on the open rows) × 1.05 ≤ the per-job stop.
