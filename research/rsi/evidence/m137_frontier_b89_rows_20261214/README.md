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

## CP1 (val, both arms) — OPEN_CP2 (S4N, S3H open; S1L FALSIFIED)

Spec `fanout/jobs/m137-cp1-20261214.json` @ 07787835 → fan-out run **49213551313**: cp1-48500 AMD EPYC 9V74 62.8 min,
cp1-48600 AMD EPYC 9V74 63.0 min, cp1-48700 AMD EPYC 9V45 55.0 min. 144/144 rc 0, nothing cut, **1,828,974
decisions**. `collect --cp cp1` (runner manifests checked) → `cp1.json`; `recompute --cp cp1` → reproduced.

| row | REF B89 mean | ARM mean | ratio | REF clears | ARM clears | verdict |
|---|---|---|---|---|---|---|
| S1L | 19,130.96 | 17,646.83 | 0.922 | 22 | 19 | **FALSIFIED** (row) |
| S4N | 16,970.00 | 18,804.54 | 1.108 | 13 | 19 | **OPEN** |
| S3H | 8,332.62 | 10,642.00 | 1.277 | 0 | 2 | **OPEN** |

All 75 reported clears genuine → self-continue to CP2 on S4N and S3H (ARM dev only).

Per lineage (48500 / 48600 / 48700), clears REF vs ARM: S1L 7/8/7 vs 6/6/7; S4N 4/5/4 vs 6/6/7; S3H 0/0/0 vs 2/0/0.
Mean value REF vs ARM: S1L 18,754/20,000/18,639 vs 17,276/17,704/17,960; S4N 15,191/18,189/17,530 vs
18,629/18,761/19,023; S3H 7,139/8,813/9,045 vs 11,547/9,802/10,577.

Report (mechanism, pooled REF vs ARM): deaths S1L 28 vs 35, S4N 49 vs 40, S3H 72 vs 70; confirmed Bombs rule / learned
S1L 25/37 vs 39/38, S4N 9/40 vs 29/41, S3H 7/69 vs 19/89; stock empty at death S1L 4 vs 7, S4N 6 vs 13, S3H 16 vs 27;
override rate S1L 3.2 vs 3.9 %, S4N 4.8 vs 4.9 %, S3H 5.8 vs 6.4 %.

CP2 launch (`cp2-launch`): used 1,967,207 (checks 138,233 + CP1 1,828,974); rows S4N + S3H; per-job worst 640,480 =
per-job stop; projections 2 × ARM CP1 decisions × 1.05 ≤ 467,301 ✔; used + 3 × 640,480 + reserve 40,030 = 3,928,677 ≤
6.0M ✔.

## CP2 (dev 42152–42167, ARM only, S4N + S3H) — H137 SUPPORTED (S3H); S4N FALSIFIED

Spec `fanout/jobs/m137-cp2-20261214.json` @ 791d8fa3 (after CP1 T-20261128-440 opened S4N / S3H) → fan-out run
**49223927140**: cp2-48500 Intel Xeon 6975P-C 77.1 min, cp2-48600 AMD EPYC 7763 86.6 min, cp2-48700 Intel Xeon 6975P-C
72.1 min. 96/96 rc 0, nothing cut, **1,315,617 decisions**. `collect --cp cp2` (manifests checked) replayed the
lowest-seed ARM clear of each row in a fresh process: S4N 42152 / 48500 (17,806 steps) and S3H 42153 / 48700 (14,829
steps), both open-loop **digest-equal** (32,635 replay decisions). `recompute --cp cp2` → reproduced. REF = the committed
M113 CP2 (S4N) / M117 CP2 (S3H) B89 dev files (manifests intact; recount 39 / 8 = brief).

| row | REF B89 dev clears | ARM dev clears | value ratio | per-lineage ARM clears (48500/48600/48700) | verdict |
|---|---|---|---|---|---|
| S4N | 39 | 32 | 0.957 | 13 / 9 / 10 (REF 12 / 15 / 12) | **FALSIFIED** (clears < REF; ratio < 0.98) |
| S3H | 8 | **12** | **1.115** | 8 / 1 / 3 (REF 2 / 3 / 3) | **SUPPORTED** (≥ 11, ≥ 1.02, all genuine, replay ✔) |

S1L was closed FALSIFIED at CP1. **H137 SUPPORTED** (a row is SUPPORTED): the M121 ARM stack is the better S3 Hard stack
(12/48 vs 8/48 dev genuine clears, value +11.5 %). B89-COMBO keeps S1L and S4N. All ARM reported clears genuine.

Report (mechanism, pooled REF vs ARM, dev): S4N deaths 76 vs 98, confirmed Bombs rule / learned 19/78 vs 64/94, stock
empty at death 6 vs 29, override 4.8 vs 4.7 %; S3H deaths 134 vs 128, Bombs 30/171 vs 40/161, stock empty 44 vs 47,
override 5.7 vs 6.7 %. Limit: 8 of the 12 S3H ARM clears come from lineage 48500.

Side by side with M123 (comb fork inside B89, same dev seeds; report only): S4N M123 32 / M137 32 (REF 39); S3H M123
11 (ratio 1.105) / M137 12 (ratio 1.115) (REF 8); S1L M123 38 (REF 40) / M137 not run on dev (FALSIFIED at CP1).

**Decisions M137: 3,315,459** (checks 138,233 + CP1 1,828,974 + CP2 1,315,617 + replays 32,635) ≤ 5.0M; 1 of ≤ 2 runs.
