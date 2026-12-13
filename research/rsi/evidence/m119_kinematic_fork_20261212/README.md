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

## CP1 result (`cp1.json`, `cp1/`; fan-out run 48953090002) — PASS, not unambiguous → stop for the supervisor

Spec `m119-cp1-20261212` @ 44fe26d9 → run **48953090002**: cp1-48500 AMD EPYC 9V45 57.9 min, cp1-48600 AMD EPYC 7763
93.2 min, cp1-48700 Intel 6975P-C 64.8 min; 144/144 episodes rc 0, nothing cut; collected with manifests checked;
`recompute --cp cp1` → reproduced. **2,351,239 decisions.**

| stage (val, 24 eps per arm) | REF (v1 fork) mean | ARM (fd2_m0) mean | ARM/REF | bar | genuine clears REF / ARM |
|---|---|---|---|---|---|
| S6 Easy 30k | 16,990.50 | 19,274.54 | **1.134** | ≥ 1.08 ✔ (unambiguous ≥ 1.15 ✘) | 0 / 0 |
| S5 Easy 30k | 18,873.71 | 20,075.08 | **1.064** | ≥ 1.00 ✔ (≥ 1.03 ✔) | 7 / 10 |
| S3 Normal 20k | 17,873.83 | 18,356.38 | **1.027** | ≥ 0.97 ✔ (≥ 1.00 ✔) | 17 / 18 |

All reported clears genuine (35/35). → **PASS_STOP** (pass, but S6E 1.134 < 1.15) → no CP2 / dev episode; the CP2 gate
(unambiguous CP1) stays closed. Pooled S5E+S6E ratio (the CP2 statistic) on val: 1.097.

Report: per lineage S6E REF / ARM 18,402.9 / 19,699.9 (48500), 15,783.5 / 20,421.6 (48600), 16,785.1 / 17,702.1 (48700);
S5E 18,437.2 / 16,681.5, 18,203.5 / 20,377.2, 19,980.4 / 23,166.5 (48500 lower); S3N 16,699.0 / 19,355.9,
16,922.5 / 16,916.2, 20,000.0 / 18,797.0. Override rate REF / ARM: S6E 4.85 % / 6.87 %, S5E 4.02 % / 5.29 %, S3N 2.92 % /
3.91 % (all ≤ 15 %). Fork2: FD2 used for 98.6–99.0 % of projectile rows (FD1 0.5–0.7 %, v1 fallback 0.5–0.8 %); the
fork2 guard's action differs from the v1 guard's on the same states on 1.8–2.8 % of decisions; 120,541 sync checks, all
equal. Confirmed Bombs (rule / learned / both) REF vs ARM: S6E 12/49/1 vs 16/62/0; S5E 17/61/12 vs 32/37/10; S3N
13/87/5 vs 17/82/0. Stay share S6E 0.798 vs 0.774 (no freeze). Mechanism: S6 life losses with an override in the 30
decisions before death REF 60/73 (0.82) vs ARM 60/75 (0.80) — fork2 overrides more but S6 deaths are not removed;
the gain is later deaths (no S6 clear; no episode alive at the 30k cap).
Budget so far: step 0 1,017,670 + smoke 15,719 + checks 148,091 + CP1 2,351,239 = **3,532,719** (≤ 6.5M).
`cp2-launch` (report): ok, per-job stop 1,280,720, projections 2 × ARM CP1 × 1.05 = 845,920 / 861,519 / 823,320.

## Amendment A (supervisor Cycle 82, brief `claude/taisei-rsi-worker-brief-20261213.md` lane A §1) — CP2 dev, criteria unchanged

Committed as ledger `experiment_plan` "M119 Amendment A" (cites prereg T-20261128-391 and CP1 T-20261128-392) **before
any M119 dev episode**. Supervisor verdict on CP1: PASS, not unambiguous (S6E 1.134 < 1.15) → G6 rule 3: continue to
CP2. The pinned `m112.cp2_gate` (rebound mark `AMEND_A_MARK = 'M119 Amendment A'`) opens on a CP1 measurement with
`cp1_pass` true followed by this event citing it; tested in `test_m119_kinematic_fork.AmendmentA` (order, citation,
mark, kind, CP1-pass, sealed refused). No driver or criteria change.
CP2 exactly as preregistered: (1) 3-episode REF identity gate (`cp2-identity`: LATE-107 48600 / 42152 × S5E, S6E, S3N
through this driver's REF child == the committed M115 CP2 LATE dev files; mismatch → stop, wake the supervisor);
(2) ARM only on dev 42152–42167 × 3 lineages (S5E 30k, S6E 30k, S3N 20k = 144 eps), per-job stop 1,280,720;
REF = the committed M115 CP2 LATE dev (S5E 17,462.00 / 11 clears, S6E 18,294.50 / 0, S3N 17,864.02 / 36).
SUPPORTED iff pooled S5E+S6E 30k ARM/REF ≥ 1.08 AND S3N ≥ 0.97 AND ARM S5E genuine clears ≥ 9 AND all reported clears
genuine. First S6 capability (separate): ARM S6E genuine clears ≥ 3/48 AND lowest-seed clear replays digest-equal.
FALSIFIED iff pooled < 1.00. Else INDETERMINATE. Replay the lowest-seed ARM S5E and S3N dev clears (digest-equal).
Budget: M119 ≤ 6.5M (used 3,532,719), hard stop 7.8M; `cp2-launch` ok (per-job stop 1,280,720).

### CP2 identity gate (`cp2_identity/identity.json`) — **PASS**
REF `m111_late_of_48600` (LATE-107-COMBO, v1 fork) on dev seed 42152, one episode per stage (S5E 30k, S6E 30k, S3N 20k),
through this driver's REF child (local Intel Xeon @ 2.30 GHz, pinned math env ATEN_CPU_CAPABILITY=default /
MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41; library b26f261c…, validate_rebuilt_sim PASS; torch 2.9.1 CPU, Python
3.13): report, decisions, value, trace, shield rows, Bomb / learned / m97obs / stage records all **equal** the committed
M115 CP2 LATE files (`fanout/results/m115-cp2-20261212/cp2-48600/`, manifest checked) on 3/3 stages. **40,465
decisions.** → REF dev = the 144 committed M115 CP2 LATE-107 episodes. Next: spec `m119-cp2-20261212` (ARM only).

## CP2 result (`cp2.json`, `cp2/`; fan-out run 49066603293) — **H119 SUPPORTED** (criteria unchanged, Amendment A)

Spec `m119-cp2-20261212` @ d7ee3d7f → run **49066603293**: cp2-48500 Intel Xeon Platinum 8573C 110.2 min, cp2-48600
AMD EPYC 7763 119.0 min, cp2-48700 Intel 6975P-C 82.5 min; 144/144 ARM episodes rc 0, nothing cut; collected with
manifests checked; REF = the 144 committed M115 CP2 LATE-107 dev episodes (M115 runner manifests checked; identity
gate above). `recompute --cp cp2` → reproduced. **2,451,802 decisions.**

| stage (dev 42152–42167 × 3 lineages, 48 eps) | REF LATE-107 (v1 fork; M115 CP2) | ARM (fd2_m0 fork2) | ARM/REF | bar | genuine clears REF / ARM |
|---|---|---|---|---|---|
| S5 Easy 30k | 17,462.00 | 20,349.75 | 1.165 | — | 11 / **17** (≥ 9 ✔) |
| S6 Easy 30k | 18,294.50 | 19,601.02 | 1.071 | — | 0 / 0 |
| **S5E + S6E pooled 30k** | 17,878.25 | 19,975.39 | **1.117** | ≥ 1.08 ✔ | — |
| S3 Normal 20k | 17,864.02 | 17,861.31 | **0.9998** | ≥ 0.97 ✔ | 36 / 35 |

All 52 reported ARM clears genuine (M112 genuine: M97 native checks + M104 stage check) ✔ → **SUPPORTED** (pooled
1.117 ≥ 1.08, S3N 0.9998 ≥ 0.97, ARM S5E genuine clears 17 ≥ 9, all genuine). **First S6 capability: not claimed**
(ARM S6E genuine clears 0/48; no replay).
Replays (open loop, digest-equal, local, pinned math env): lowest-seed ARM S5E clear 42153 / 48500 (17,623 steps, won)
`replay_fork2_s5e/`; lowest-seed ARM S3N clear 42152 / 48500 (17,183 steps, won) `replay_fork2_s3n/` (brief 2026-12-13;
outside the collect rule, does not enter `cp2.json`).
Report: per lineage ARM vs REF mean value S5E 22,104 / 22,609.9 / 16,335.4 vs 22,753.9 / 14,555.4 / 15,076.6
(48500 / 48600 / 48700; 48500 slightly lower, 48600 +55 %); S6E 20,185.6 / 18,813.2 / 19,804.2 vs 19,808.6 / 15,090.8 /
19,984.1; S3N 18,580.4 / 15,869.1 / 19,134.5 vs 18,866.7 / 15,617.4 / 19,108.0. ARM S5E clears per lineage 7 / 8 / 2
(REF 8 / 1 / 2). Override rate ARM / REF: S5E 5.22 % / 3.93 %, S6E 6.60 % / 5.35 %, S3N 3.78 % / 3.06 % (all ≤ 15 %).
Fork2: FD2 on 98.6–99.0 % of projectile rows, FD1 0.5–0.7 %, v1 fallback 0.5–0.7 %; the fork2 guard's action differs from
the v1 guard's on the same states on 1.8–2.7 % of decisions; 245,244 sync checks, all equal. Confirmed Bombs (rule /
learned / both) ARM vs REF: S5E 53 / 80 / 25 vs 39 / 121 / 11; S6E 39 / 105 / 1 vs 32 / 107 / 2; S3N 31 / 165 / 2 vs 40 /
173 / 7. Stay share S5E 0.652 vs 0.648, S6E 0.780 vs 0.793, S3N 0.704 vs 0.708 (no freeze). Mechanism: S6 life losses
with a shield override in the 30 decisions before death ARM 131/150 (0.87) vs REF 113/150 (0.75) — as at CP1, fork2
overrides more but does not remove S6 deaths; the S6 gain is later deaths (boss phase index reached up to 16 in both
arms; no episode alive at the 30k cap).
**M119 budget:** step 0 1,017,670 + smoke 15,719 + checks 148,091 + CP1 2,351,239 + identity 40,465 + CP2 2,451,802 +
replays 34,806 = **6,059,792** (≤ 6.5M; hard stop 7.8M); 2 of ≤ 2 worker runs. tti_fork2.py is a new shield method:
auditor run 23 must pass before this result counts.
