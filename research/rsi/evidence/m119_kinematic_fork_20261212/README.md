# M119 — kinematic fork v2 for the S30F shield on Stages 5/6 (lane A, LONG, run 1)

Brief: `claude/taisei-rsi-worker-brief-20261212-f.md` (lane A section; supervisor Cycle 80). Task ID **M119**.

## Step 0 declaration (committed BEFORE any step-0 metric is computed)

- New opt-in module `research/rsi/tti_fork2.py` (sha256 in `step0/declaration.json`): replaces only the enemy-projectile
  position model of the shield's TTI fork with finite differences of the projectile's own observed positions
  (FD1: velocity from the last two observed frames; FD2: + second difference held constant); lasers, geometry, player
  paths, horizon and encoding = v1. Observation-only (no environment object; AST test), history in frame order.
  `test_tti_fork2.py`: v1 identity with `obs_tskill3.tskill3_block` (30 random snapshots incl. a laser), FD1 / FD2
  exactness on linear / quadratic motion, fallback, margin, decoding, the no-oracle contract.
- Selection script `research/rsi/m119_step0_select.py` (sha256 in the declaration); family, samples, metrics, selection
  rule, gate and fidelity checks are in its docstring and `step0/declaration.json`:
  - DEATHS = M118's declared S5 + S6 sample, life losses of M118 primary class B or C: **104** (from M118's committed
    diag files);
  - GUARD = M100 final s3e 125000–125003 + M98 final s1h 135000–135003 (M75-107 BOMB, 3 lineages; 24 episodes);
  - exact re-simulation cost 1,017,694 decisions (≤ 1.2M).
- Plumbing smoke (before the declaration, OUTSIDE the sample, never counted): `smoke/` — M115 CP1 S5E LATE 48600 /
  141002 (deaths 1433, 3670; 3,669 decisions) and M98 S1H 48500 / 135004 (guard path; 12,050 decisions); both fidelity
  checks pass (v1 of `tti_fork2` == obs block == logged shield rows). One fix before the declaration: the history
  refused a decision whose logical frame did not advance (end of a stage); such a decision now replaces that frame's
  entry (`tti_fork2.ProjectileHistory.push`; test updated). 15,719 decisions.

## Step 0 result (selection; `step0/selection.json`, `step0/deaths.json`, `step0/child/`)

Run `m119_step0_select.py run` then `compute` (script and tti_fork2 unchanged since the declaration, checked by `run`).
70 re-simulated episodes (46 death episodes holding the 104 B/C life losses + 24 guard episodes), **0 skipped**: every
fidelity check passed (pre-alive every step; tti_fork2 'v1' == obs block == logged shield rows at every metric decision
and every 10th decision). 1,017,670 re-simulation decisions (declared 1,017,694).

| member | coverage k−5 (104 B/C deaths) | new-alarm rate (315,921 alive guard decisions) | coverage k−10 | S5 | S6 | S6 nonlinear NOCLEAR (24) |
|---|---|---|---|---|---|---|
| v1 (reference) | 0.058 | 0 | 0.029 | 0.085 | 0.022 | 0.000 |
| fd1_m0 | 0.423 | 0.52 % | 0.385 | 0.356 | 0.511 | 0.917 |
| fd1_m1 | 0.615 | 4.22 % ✘ | 0.558 | 0.508 | 0.756 | 1.000 |
| **fd2_m0** | **0.442** | **1.18 %** | 0.365 | 0.373 | 0.533 | 0.917 |
| fd2_m1 | 0.587 | 4.72 % ✘ | 0.548 | 0.492 | 0.711 | 0.958 |

Selection rule (rate ≤ 2.0 %, highest coverage): eligible fd1_m0, fd2_m0 → **selected fd2_m0 (FD2, margin 0),
coverage 0.442 ≥ 0.30 → GATE PASS**. Guard rate per stage (fd2_m0): S3E 1.87 %, S1H 0.37 %. Coverage per lineage
(fd2_m0) 48500 0.44 / 48600 0.47 / 48700 0.42; class B 0.31, class C 0.47. FD2 history covered 98.7 % of guard
projectile rows (FD1-only 0.6 %, v1 fallback 0.7 %).

## Checks before the preregistration (`checks/checks.json`, PASS, 148,091 decisions, local, pinned math env)

Driver `research/rsi/m119_kinematic_fork.py` (thin wrapper over pinned m115_late_combo.py 6ac5d535… → m112 4f580ac7…;
FORK2 = fd2_m0, checked against `step0/selection.json`; tests `test_m119_kinematic_fork.py`):

- pins ok (tti_shield_ext 4690b012, oracle_lookahead 558d2791, tti_shield_bomb c3c14a5b, m98 f40ef906, m112 4f580ac7,
  m115 6ac5d535, tti_fork2 3e2597d1); 6 model gates ok (both arms = the M111 LATE-107 file per lineage); seed block
  139000–139999 free (59,071 files / 65,648 seed integers; 0 ledger hits).
- **REF identity exact** with the committed M115 CP1 LATE-107 episodes 48600 S5E 141000 / S6E 141100 / S3N 141200
  (report, decisions, value, trace, shield rows, Bomb / learned / M97 / stage records; no fork2 record).
- **V1CHK exact**: the ARM wrapper with tti_fork2 'v1' on S5E 141000 equals the committed REF episode on every field
  (17,401 decisions, 1,741 sync checks, guard never differs from v1) → the wrapper changes nothing but the fork.
- **ARM pipelines** (48600; 139990 S5E / 139991 S6E / 139992 S3N; never counted): stage / difficulty every step,
  learned skill == evaluate's argmax every decision, fork2 record ok (sync checks every 10th decision all equal),
  Bombs natively confirmed (rule 3, learned 4), guard action differs from the v1 guard on 1.5–2.0 % of decisions,
  override rate 2.1–5.2 %; open-loop replays digest-equal 3/3.

## Preregistration (ledger experiment_plan "M119 preregistration"; criteria = brief 2026-12-12-f, verbatim)

- Arms (identical stack, one variable): REF = LATE-107-COMBO exactly as M115's ARM (LATE-107 + S30F v1 fork + pinned M98
  rule + M112 learned-request layer); ARM = the same with **fd2_m0** fork2 in the S30F guard's TTI (the M98 rule's
  t ≤ 10 gate reads the same row → fork2 too).
- **CP1** val, both arms, S5E 139000–139007 (30k), S6E 139100–139107 (30k), S3N 139200–139207 (20k guard) × 3
  lineages = 24 eps per arm per stage. PASS iff ARM/REF S6E 30k mean ≥ 1.08 AND S5E ≥ 1.00 AND S3N ≥ 0.97 AND all
  reported clears genuine. Unambiguous (self-continue) iff S6E ≥ 1.15 AND S5E ≥ 1.03 AND S3N ≥ 1.00. Miss with
  S6E < 1.00 → FALSIFIED (stop). Other misses (and a non-unambiguous pass) → stop, wake the supervisor.
- **CP2** dev 42152–42167 × 3, ARM only (144 eps); REF = committed M115 CP2 LATE-107 dev episodes (S5E 17,462.00 / 11
  clears, S6E 18,294.50 / 0, S3N 17,864.02 / 36) after the 3-episode identity gate (48600 / 42152 per stage; mismatch →
  stop). **SUPPORTED** iff ARM/REF (S5E+S6E pooled 30k mean) ≥ 1.08 AND S3N ≥ 0.97 AND ARM S5E genuine clears ≥ 9 AND all
  reported clears genuine. **First S6 capability**: ARM S6E genuine clears ≥ 3/48 AND the lowest-seed clear replays
  digest-equal. **FALSIFIED** iff pooled < 1.00. Else INDETERMINATE.
- Report only: per lineage; override rate (note > 15 %); fork2 fallback-to-v1 share; Bombs by source; stay share;
  mechanism = share of S6 life losses with an override in the 30 decisions before death (ARM vs REF). M118-class
  re-classification of ARM S6 deaths is not run (M118's fidelity check compares v1 TTI with the logged rows, which hold
  fork2 frames for ARM).
- Budget ≤ 6.5M, hard stop 7.8M: step 0 1,017,670 + smoke 15,719 + checks 148,091; CP1 3 × 1,281,000; CP2 launched
  only per `cp2-launch` (used + 3 × stop + 140,075 ≤ 7.8M; stop = min(1,280,720, …); 2 × ARM CP1 per lineage × 1.05 ≤
  stop). Jobs ≤ 330 min. ≤ 2 worker runs.
