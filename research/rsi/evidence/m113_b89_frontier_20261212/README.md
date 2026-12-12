# M113 — ARM-B-89 as BOMB base on Stage 1 Lunatic + Stage 4 Normal (lane B)

Brief `claude/taisei-rsi-worker-brief-20261212-b.md` rank 4 (supervisor Cycle 73). Driver
`research/rsi/m113_b89_frontier.py` — thin wrapper over `m112_b89_combo.py` pinned by sha256 at its CP2 commit
(`4f580ac7…`, Amendment A @ 1a259aa5; M112 itself pins m98 f40ef906…, tti_shield_bomb c3c14a5b…, m97 dfb0df97…,
m93 3e2b8383…, m104 3dac7351…, m105 acf74bbc…). Episode / replay children are M112's unchanged; only M112's module
constants are rebound (`bind()`). New code: clears-based rules, compute over M112's `load` / `arm_report`, runner
loop, step 0, collect (replays), seed scan (M112's rule, own dirs skipped). Tests `test_m113_b89_frontier.py` (11).

**Status:** step 0 committed @ eb239656 before M112's result (not preregistered then). M112 → **SUPPORTED** (T-20261128-368
@ 63f5fc37), so M113 is eligible; the preregistration below was committed before any counted episode.

## Preregistration (written before any counted episode)

**H113** (brief, verbatim): B89's S3 Normal gain (M112 CP1: 16 vs 5 genuine clears) carries to the other frontier
settings where the BOMB stack still fails a third of games: S1 Lunatic (M99 dev 31/48) and S4 Normal (M107 dev 29/48).
- **Arms** (per lineage 48500 / 48600 / 48700), exactly as M112: REF = M75 index-107 + S30F + M98 rule (skill forced 0);
  B89 = M106 ARM-B index-89 (sha-pinned) + the same S30F + M98 rule, own skill head unforced (executed Bomb = rule OR
  learned; sources logged).
- **Groups:** s1l = Stage 1 Lunatic (difficulty 4), s4n = Stage 4 Normal (difficulty 2); cap 20,000; value = 20,000 on
  a clear else alive frames. Genuine clear = M112's `genuine` (pinned m98.genuine: M97's native checks, Bombs allowed,
  difficulty values == [d]; AND M104's stage check).
- **Seeds (lane B, block 140000–140999, scanned free twice):** val S1L 140000–140007, S4N 140100–140107 (× 3 lineages ×
  2 arms = 24 eps per stage per arm); pipeline 140990–140999 (step 0 only); dev 42152–42167 only in CP2, only after a
  succeeded M113 CP1 measurement with `cp1_unambiguous` true. Sealed never; lane A's 137000–139999 never.
- **CP1** (val, GitHub-hosted runners, one job per lineage, both arms, seed-major queue): **PASS iff pooled genuine
  clears B89 − REF ≥ +5 of 48 AND each stage B89 ≥ REF − 1. Unambiguous iff ≥ +8 AND each stage B89 ≥ REF.** A
  non-unambiguous pass stops for the supervisor; a non-pass stops (FALSIFIED if pooled B89 ≤ REF, else INDETERMINATE).
- **CP2** (dev 42152–42167 × 3, both arms, both stages, 48 per stage per arm).
- **SUPPORTED iff CP2 pooled genuine clears B89 ≥ REF + 8 of 96 AND each stage B89 ≥ REF − 2 AND every reported clear
  genuine AND the lowest-seed B89 dev clear per stage replays digest-equal. FALSIFIED iff CP1 or CP2 pooled B89 clears
  ≤ REF. Else INDETERMINATE.** Report: 20k means, deaths, Bombs by source, override rate, stay share.
- **Budget:** ≤ 5.5M, hard stop 6.5M; step 0 120,087 (done); CP1 per-job stop 640,480 (= worst case, 32 eps); CP2
  per-job stop 1,280,960 (= worst, 64 eps); replays ≤ 2 × 20,015. No episode can be cut.
- **Fallback:** FALSIFIED → M75-107 stays the BOMB base outside Stage 3 Normal.

## Step 0 (before the preregistration; local, 2 cores, pinned math env; PASS) — `step0/step0.json`

Run while M111's rerun and M112's CP2 runners worked (disclosed). Environment: local library bc1b23c2…
(build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim PASS), torch 2.9.1 CPU, Python 3.13; ATEN_CPU_CAPABILITY=
default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41 (the runners' pinned math env). **120,087 decisions.**
- Pins: m112 4f580ac7… ; B89 / REF model gates 6/6.
- **Seed scan 140000–140999: free** (40,070 files / 57,413 seed integers; ledger seed keys 0). Two ledger text hits are
  not seeds and are listed in the driver (`NON_SEED_LEDGER_HITS`, reported in step0.json): T-20261128-122
  `metrics.c0_decisions` 140832 (a decision count) and T-20261128-203 `metrics.demo_ceilings.s3e20` 140000 (a frame
  ceiling).
- **REF identity exact (report, decisions, value, cap, trace, shield rows, Bomb record, M97 observer):**
  S1 Lunatic = M99 CP1 48600 / 135500 (local; cleared at 13,963 frames, 1 rule Bomb); S4 Normal = M107 CP1 48600 /
  126301 (Intel 6975P-C runner; cleared at 17,331, 1 rule Bomb).
- **Pipeline (48600; never counted):** difficulty reported [4] / [2] and stage 1 / 4 at reset and every step for both
  arms. S1L 140990: REF cleared 13,461 (2 deaths, 3 rule Bombs confirmed); B89 cleared 12,767 (1 death, 3 learned-only
  + 1 rule Bomb, all natively confirmed). S4N 140991: REF game over 14,868 (3 deaths, 0 Bombs); B89 cleared 17,465
  (1 death, 1 learned-only Bomb confirmed). B89 learned skill == evaluate's masked argmax at every decision (12,767 /
  17,465 checked); mask version taisei_skill_mask_v2_respawn. Both B89 clears genuine (M97 native checks + stage).
- **Replays (fresh process, open loop):** both B89 pipeline episodes digest-equal (Bomb steps replayed).

## CP1 (val × 3 lineages) — **PASS, not unambiguous → stop for the supervisor (G6); no dev episode**

Spec `m113-cp1-20261212` @ dd01d488 → fan-out run **48903922177**: cp1-48500 Intel Xeon 8573C 25 min, cp1-48600 AMD
EPYC 7763 25 min, cp1-48700 AMD EPYC 7763 23 min; 96/96 episodes rc 0, nothing cut (per-job 454,104 / 463,702 /
403,687 ≤ 640,480). Collected with manifests checked → `cp1.json`, `cp1/`; `recompute --cp cp1` → cp1_reproduced true.

| Stage (24 eps per arm) | REF genuine clears | B89 genuine clears | REF 20k mean | B89 20k mean |
|---|---|---|---|---|
| S1 Lunatic 140000–140007 | 11 (4 / 5 / 2) | **23** (8 / 8 / 7) | 14,029.79 | **19,529.67** |
| S4 Normal 140100–140107 | 14 (4 / 6 / 4) | 13 (5 / 6 / 2) | 16,990.96 | 16,838.67 |
| **pooled (48)** | **25** | **36** | | |

Rule: margin **+11** ≥ +5 ✔; each stage B89 ≥ REF − 1 ✔ (S4N 13 vs 14) → **PASS**. Unambiguous needs ≥ +8 ✔ AND each
stage B89 ≥ REF — **S4N 13 < 14 ✘** → **not unambiguous → stop** (preregistered). Every reported clear genuine (36 + 25;
no genuine failures).

Report: S1L B89 per lineage 20k means 20,000 / 20,000 / 18,589 (REF 15,162 / 16,116 / 10,811); deaths B89 / REF S1L
33 / 53, S4N 55 / 52. Bombs (natively confirmed) B89 S1L learned 34 + both 2 + rule 31 (REF rule 30); S4N learned 35 +
both 1 + rule 4 (REF rule 14). Shield override rate B89 vs REF: S1L 3.3 % vs 3.9 %, S4N 4.5 % vs 5.3 %. Stay share
0.66 / 0.78 vs 0.64 / 0.80.

**Decisions:** step 0 120,087 + CP1 1,321,493 = **1,441,580** of 5.5M.

## Amendment A (supervisor Cycle 74, brief `claude/taisei-rsi-worker-brief-20261212-c.md` rank 1) — committed BEFORE any dev episode

Quoted from the brief: "M113 — Amendment A (supervisor decision, G6 rule 3: CP1 passed, not unambiguous). Verified: own
recount of the 96 committed CP1 episodes (m97obs genuine, stage/difficulty as configured, < 20k, unexplained-invulnerable
0): S1L B89 23 vs REF 11, S4N 13 vs 14; matches T-370. First commit: one `experiment_plan` event "M113 Amendment A"
(cites M113, prereg T-369, CP1 T-370) quoting this section, BEFORE any dev episode; the CP2 gate may accept CP1 T-370 +
this event (pure function + test, as M112's). CP2 exactly as preregistered (dev 42152–42167 × 3, both arms, both stages,
48 per stage per arm; per-job stop = the preregistered worst case 1,280,960). **Criteria unchanged:** SUPPORTED iff
pooled genuine clears B89 ≥ REF + 8 of 96 AND each stage B89 ≥ REF − 2 AND every reported clear genuine AND the
lowest-seed B89 dev clear per stage replays digest-equal; FALSIFIED iff pooled B89 ≤ REF; else INDETERMINATE."

- **Gate:** no code change was needed. M113 already rebinds `m112.AMEND_A_MARK = 'M113 Amendment A'`, so the pinned
  `m112_b89_combo.cp2_gate` (4f580ac7…, pure) returns CP1 **T-20261128-370** once an `experiment_plan` whose intervention
  starts with "M113 Amendment A" follows it in the ledger and cites it. New test
  `test_m113_b89_frontier.Gates.test_cp2_gate_amendment_a` (order, citation, task mark, kind, CP1-pass and dev-seed cases).
- **CP2:** spec `m113-cp2-20261212`, 3 lineage jobs, 192 episodes per job (REF + B89 × S1L + S4N × 48 dev seeds),
  per-job stop 1,280,960 = worst case (no episode can be cut). Children, models, queue, caps, genuine test and criteria
  are the preregistered ones (T-20261128-369). Collect replays the lowest-seed genuine B89 dev clear per stage.
- **Budget:** used through CP1 1,441,580 + CP2 ≤ 3,842,880 + replays ≤ 40,030 = ≤ 5,324,490 ≤ 6.5M total hard stop.

## CP2 under Amendment A (dev 42152–42167 × 3) — **H113 SUPPORTED**

Spec `m113-cp2-20261212` @ 0a65834c → fan-out run **48914471609**: cp2-48500 Intel Xeon 6975P-C 38 min, cp2-48600
Intel 6975P-C 35 min, cp2-48700 AMD EPYC 9V74 37 min; 576/576 episodes rc 0, nothing cut (per job 949,977 / 930,705 /
860,744 ≤ 1,280,960). Collected with manifests checked → `cp2.json`, `cp2/`; `recompute --cp cp2` → cp2_reproduced true.

| Stage (48 eps per arm) | REF genuine clears | B89 genuine clears | REF 20k mean | B89 20k mean |
|---|---|---|---|---|
| S1 Lunatic | 31 (13 / 8 / 10) | **40** (14 / 14 / 12) | 16,258.88 | **18,274.98** |
| S4 Normal | 29 (10 / 12 / 7) | **39** (12 / 15 / 12) | 17,180.98 | **18,820.44** |
| **pooled (96)** | **60** | **79** | | |

Rule (unchanged): margin **+19** ≥ +8 ✔; each stage B89 ≥ REF − 2 ✔ (S1L +9, S4N +10); every reported clear genuine ✔
(79 + 60, no genuine failures); lowest-seed B89 dev clear per stage replays digest-equal ✔ — S1L 42152 / 48500 (12,723
steps, won, 1 death, 3 Bombs), S4N 42152 / 48500 (16,820 steps, won, 2 deaths, 1 Bomb) → **SUPPORTED**.

Report: REF reproduces the committed M99 CP2 (S1L 31/48, mean 16,258.88) and M107 CP2 S4 (29/48, 17,180.98) numbers
exactly (same models, stack and dev seeds). Deaths B89 / REF S1L 72 / 80, S4N 76 / 95. Bombs (natively confirmed)
B89 S1L learned 82 + both 4 + rule 49 (REF rule 84), S4N learned 78 + both 1 + rule 19 (REF rule 34); 2 learned S4N
requests while dead (no-ops). Shield override rate B89 vs REF: S1L 3.3 % vs 4.1 %, S4N 4.8 % vs 6.0 %. Stay share
S1L 0.657 vs 0.635, S4N 0.784 vs 0.785. B89 is ahead on every lineage and both stages.

**Decisions M113:** step 0 120,087 + CP1 1,321,493 + CP2 2,741,426 + replays 29,543 = **4,212,549** (≤ 5.5M; hard stop
6.5M).
