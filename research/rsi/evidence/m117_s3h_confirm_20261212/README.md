# M117 — Stage 3 Hard capability confirmation: B89-COMBO (primary) + LATE-107-COMBO (report only), dev only (lane B)

Brief `claude/taisei-rsi-worker-brief-20261212-e.md` rank 1 (supervisor Cycle 79). Eval only, no training.
Driver `research/rsi/m117_s3h_confirm.py` (tests `test_m117_s3h_confirm.py`, CI-registered; fan-out allowlist
`m117-cp2`, additive lines in `fanout/plan.py`).

## Why

M116 CP1 (val 142100–142107, preregistered T-20261128-380, CP1 T-20261128-383) gave B89-COMBO **3/24 genuine Stage 3
Hard clears** (one per lineage, 15,888–16,498 frames), the first Stage 3 Hard clears observed; HN-107 cleared none. Its
val gate (≥ 1/24, all genuine) is met by that committed, preregistered data, so this task is the **dev confirmation**.
M116 itself was closed INDETERMINATE by the supervisor (T-20261128-384).

## Design

- **Primary agent fixed now, before any dev S3H episode: B89-COMBO** = M106 ARM-B index-89 (`m106_bomb_of_<p>`;
  M112's pinned sha AND the M106 runner manifest) in the BOMB stack (S30F + pinned M98 rule + M112's learned-request
  layer, own skill head unforced). **LATE-107-COMBO** = M111 ARM-L index-107 (`m111_late_of_<p>`, sha 4672d401… /
  8995cd24… / c3298e4a… = pinned `m115_late_combo.py` 6ac5d535… LATE_SHA AND the M111 runner SHA256SUMS), same stack,
  runs on the same dev seeds **as report only** — it cannot be promoted by this task's dev result (choosing it later
  would be selection on dev).
- **Thin wrapper** over pinned `m116_hn_combo.py` **0dbce5be…** (→ pinned `m113_b89_frontier.py` 11552eb2…,
  `m112_b89_combo.py` 4f580ac7… → m98 f40ef906…, tti_shield_bomb c3c14a5b…, m97 dfb0df97…, m93 3e2b8383…, m104
  3dac7351…, m105 acf74bbc…). No pinned file edited. Episode / replay children = M112's unchanged; the learned layer is
  installed for both arms (M116's `_m112_who`, as M115 does for LATE-107). Runner = `m116.cmd_runner`, collect =
  `m116.cmd_collect`, run with M116's module constants rebound (constants only: task id / marks, out dir, the one stage
  group, seeds, identity, scan block, job name, budgets, ME, arm naming, model gates). New code: the dev gate (the M117
  preregistration — the brief makes this a dev-only task), the verdict rule, compute (over M112's `load` /
  `arm_report`), replay targets, step 0, seed scan.
- **Stage**: `s3h` = Stage 3 Hard (difficulty 3), cap 20k (value 20,000 on a clear else alive frames).
  **Dev 42152–42167** × 3 lineages × {B89, LATE} = **96 episodes**, one runner job per lineage (32 episodes, seed-major,
  B89 then LATE), per-job stop = worst case 32 × 20,015 = **640,480** (no episode can be cut).
  Pipelines 143990–143999 (step 0 only, never counted). Seed block **143000–143999** (lane B 143000–144999). No val
  block (M116's val is the val evidence). Sealed never; lane A's 138000–138999 never.
- **Genuine clear** = report cleared AND M97 observer final stage_clear 1, game_over 0, practice 0, continues 0,
  logical_frame < cap, unexplained-invulnerable 0, difficulty == [3], AND M104's stage check (M112's `genuine`).
- Collect: manifests checked; open-loop replay (fresh process, M97 observer) of the **lowest-seed B89 genuine S3H dev
  clear** (criterion) and of LATE's (report).

## Criteria (brief 2026-12-12-e, verbatim)

- **SUPPORTED** (candidate first Stage 3 Hard capability, "with skills: Bombs" row) iff B89-COMBO dev S3H genuine clears
  **≥ 3/48** AND all reported B89 clears genuine AND the lowest-seed B89 clear replays digest-equal.
- **FALSIFIED** iff B89 **0/48**. Else (1–2/48) **INDETERMINATE**.
- Report only: LATE clears / 20k means on the same seeds, per-lineage clears, deaths, Bombs by source, boss-phase death
  share, override rate.
- Counts only via the auditor (run 23). Fallback (brief): FALSIFIED → the M116 val clears were luck; Stage 3 Hard stays
  open.

## Budget

≤ 1.6M, hard stop 2.0M: step 0 ≤ 150,000 (used **37,778**) + CP2 3 × 640,480 (worst) + replays 2 × 20,015. Expected
≈ 1.0–1.3M.

## Step 0 (before the preregistration; local Intel Xeon, pinned math env ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT,
ONEDNN_MAX_CPU_ISA=SSE41) — PASS, 37,778 decisions

- Pins: m116 0dbce5be…, m115 6ac5d535…, m113 11552eb2…, m112 4f580ac7…; model gates 6/6 (sha == committed manifest).
- Seed scan 143000–143999: free (56,497 files, 64,275 seed integers; no ledger seed-key or text hit; no USED overlap).
- **B89 identity exact** vs the committed M116 CP1 B89 S3 Hard **clear** 48600 / 142102 (AMD EPYC 9V45 runner):
  report, decisions, value, cap, model sha, trace, shield, Bomb record, M97 observer, learned record and stage record all
  identical (15,888 frames, 7 Bombs, cleared, digest 2618210907280126237).
- **LATE pipeline** 48600 / 143990 (S3 Hard): difficulty 3 reported at reset and every step, stage 3 at every snapshot
  (10,946), M97 clear flags present, learned skill == evaluate's masked argmax at every decision, game over at 10,945
  frames (3 deaths); **4 learned + 1 rule Bomb natively confirmed**; open-loop replay digest-equal. Not counted.
- Library `libtaisei_sim.so` 4500382f… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim PASS),
  torch 2.9.1+cu128 CPU, Python 3.13.18.

## Preregistration

Ledger **T-20261128-385** (experiment_plan), committed with this README, before any dev episode. Driver at
preregistration: `m117_s3h_confirm.py` sha256 `af9fcfd1b7791b8f2a50292e0c0cb4a3d6103e749977e81336320932177418e6`, tests `test_m117_s3h_confirm.py` sha256 `7cfc4d69e053d5fca246136bb4e3e6e6a926f1ad04d3a32a04e1cb584385c06f` (10 tests).

## CP2 (dev) result — **H117 SUPPORTED** (review_required; counts only via the auditor, run 23)

Spec `fanout/jobs/m117-cp2-20261212.json` @ 8f18201b → fan-out run **48940349794** (48500 Intel 6975P-C 33.1 min,
48600 Intel 6975P-C 28.9 min, 48700 AMD EPYC 9V45 24.0 min; 96/96 episodes rc 0, nothing cut). Collected with manifests
checked (`cp2/`, `cp2.json`); `recompute` → cp2_reproduced true.

- **B89-COMBO (primary) dev S3 Hard genuine clears 8/48** (48500 **2**, 48600 **3**, 48700 **3**) ≥ 3 ✔; reported
  clears 8, **all 8 genuine** ✔ (clear frames [15236, 16265, 16449, 16617, 16739, 16955, 17305, 17430]); **lowest-seed B89 clear 42152 / 48600 replays
  open-loop digest-equal** (17,305 steps, 8 Bombs, won; `replay_b89_s3h/`) ✔ → **SUPPORTED** — candidate first Stage 3
  Hard capability ("with skills: Bombs" row): learned base + S30F shield + fixed M98 rule + learned Bombs (test-time
  stack, not learned-only).
- B89 20k mean 10,735.98 (per lineage 10,390.94, 10,878.12, 10,938.88); deaths 134;
  Bombs natively confirmed 202 (learned 171, rule 30, both 1; 6 learned requests while dead = no-ops);
  shield override rate 5.73 %; boss-active life losses 59 / 140 (42 %; boss phase 1: 47); 0 alive at the cap.
- **Report only — LATE-107-COMBO** on the same seeds: genuine clears **7/48** (2 / 2 / 3), all genuine, lowest-seed
  clear 42152 / 48700 replays digest-equal (15,857 steps, 8 Bombs); 20k mean 11,312.33 (per lineage
  12,141.19, 9,885.88, 11,909.94); deaths 137; Bombs 213
  (learned 180, rule 29, both 4); override 4.84 %;
  boss-active life losses 67 / 138 (49 %). LATE cannot be promoted by this task (selection on dev).
- Val → dev: B89 3/24 val (M116) → 8/48 dev, consistent.

**Decisions M117: 1,092,468** (step 0 37,778 + CP2 1,021,528 + replays 33,162) ≤ 1.6M.
Ledger: CP2 measurement **T-20261128-387** + result **T-20261128-388** (both review_required).
