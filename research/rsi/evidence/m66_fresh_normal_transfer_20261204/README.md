# M66 — fresh-seed replication of the E28r zero-shot Stage 1 Normal transfer (evaluation only)

Brief: `claude/taisei-rsi-worker-brief-20261203-d.md` task M66 (rank 1), dispatched by the supervisor (Cycle 29,
2026-12-04 11:48 SGT). Worker A. Base `ecdb94af`. Driver: `research/rsi/m66_fresh_normal_transfer.py`
(tests: `research/rsi/test_m66_fresh_normal_transfer.py`). No training.

## Preregistration (ledger T-20261128-199, committed before any 44000–44015 episode)

**Hypothesis H66 (brief):** the three verified E28r children (M63 final weights, unchanged) play Stage 1 **Normal**
far better than teacher v3-m3 on seeds none of them or the supervisor has ever seen, as M64's dev-seed numbers say
(arm 29/48 clears vs teacher 2/16).

**Agents:** `evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt`
(sha256 fc7ef744… / e2901d7a… / e379753e…, = M63's SHA256SUMS; checked in every episode process) and the reference
teacher v3-m3, all on the same seeds.

**Seeds:** fresh block **44000–44015** (16 seeds): not dev (42152–42167), not sealed (43000–43099), not any training
block. After M66 this is a used "replication" block: never train on it.

**Eval path (unchanged code):** students through the M64 episode child (`m64.cmd_episode_d` = M54/M61/M63
`m54.cmd_episode` with EnvConfig difficulty 1 → 2 by the M56 method + M56's read-only `State.difficulty` observer):
Stage 1, difficulty 2, 20k cap, wall mask on, deterministic argmax, skills NONE. Teacher through M56's own episode
child (`m56.cmd_episode`, policy v3m3, difficulty 2, 20k cap). The M66 child only replaces the allowed-seed lists of
those modules with the one seed of the episode; it refuses any seed outside 44000–44015 ∪ {42152}, refuses sealed seeds,
and refuses every 44000–44015 episode unless this preregistration is in the ledger. One native init per process.
`State.difficulty == 2` is checked at reset and at every pre-step state (any mismatch fails closed).

**Criteria (brief verbatim):**
- **SUPPORTED:** all of: ΣC_N(arm) ≥ **20/48**; arm mean S_N ≥ **1.25 ×** teacher S_N on the same 16 seeds; C_N ≥ 5
  on ≥ 2/3 candidates; Bombs 0 and fatal outward 0 in every episode; difficulty 2 on every step.
- **FALSIFIED:** ΣC_N(arm) ≤ **12/48**, or arm mean S_N < **1.10 ×** teacher S_N.
- Otherwise INDETERMINATE; any incomplete agent (incl. the teacher) → INDETERMINATE.
- Definitions (as M64): S_N = clear-as-cap mean over the 16 seeds (20,000 if won, else alive frames); arm mean S_N =
  mean of the three candidates' S_N; C_N = clears (report `cleared`). "Every episode" for Bombs / fatal outward =
  the arm's 48 primary episodes (fatal outward = `survival_dodge_audit` fatal outward-command decisions on the
  students' compact traces, as M54/M64; the teacher has no wall mask and no such trace field — its Bombs are
  reported). Difficulty 2 on every step: all 64 primary episodes (arm + teacher).
- Declared by the brief: SUPPORTED + no BLOCKING audit → a **verified improvement** (Stage 1 Normal row: learned
  students clear Normal far above the teacher, on fresh seeds). Not a G2 milestone.

**Report only (cut order fixed now):** (1) Stage 1 Easy on the same 16 seeds for the arm, run after all primary
episodes, seed order (44000 → 44015, the three agents per seed), each episode reserving its worst case 20,015 before
it starts, until the 1.2M hard stop or the 0.6M Easy limit — the projection below says ≈ 0.59M would be needed and
≈ 0.46M will be left, so **expect roughly 30–40 of the 48 Easy episodes; the rest are skipped by the budget, not
selected**; (2) per-seed first-hit decisions vs the teacher's ≈ 3,250 / ≈ 4,590 death points (M62 windows
3,240–3,260 / 4,580–4,600); (3) dev-vs-fresh gap per candidate and for the teacher (dev = M64's committed parent
Normal numbers, M56's teacher reports).

**Budget:** hard stop **1.2M** decisions incl. checks; ≤ 2 h per process; whole run ≤ 2 h.

**Next by verdict (brief):** SUPPORTED → supervisor verifies, auditor (G5 a), scoreboard + progress report; M65
next. FALSIFIED → the M64 parents' dev numbers were seed luck; record it; M65 next. INDETERMINATE → report; M65 next.

## Checks before the preregistration (`checks/checks.json`, PASS)

- **(a) eval-path identity:** E28r-48500 Normal 42152 through the M66 student child = M64's committed
  `parents/e28r_48500/eval_s1n/s1_42152` on trace, report, obs, lasers, m56obs, fatal, difficulty and m56meta
  (11,744 decisions, won, 1 death, reported difficulty [2]). The `.tsr` replay container is not byte-identical
  (report only, as in M46/M47/M53: the container is not byte-stable across library builds). v3-m3 Normal 42152
  through the M66 teacher child = M56's committed `eval/v3m3/eval_42152` on trace, report, m56obs and difficulty
  (9,691 decisions, 3 deaths, reported difficulty [2]). Model sha256 3/3 = M63's SHA256SUMS.
- **(b) seed scan:** every integer stored under a seed-named key in every `*.json` / `*.jsonl` under
  `research/rsi/evidence` (M64 check (e) method, `m64._seed_values` unchanged): 4,770 files, 26,672 seed integers,
  **0 in 44000–44015** (this task's own dir excluded: it lists the block). Report only: no ledger event holds any
  integer in 44000–44015 anywhere (not only under seed keys); no literal 44000–44015 in `research/rsi/*.py` or
  `my_test/**/*.py`. A refused-seed smoke (44000 before the preregistration; sealed 43001) exited before any native
  init.
- **(c) wall projection:** rates from the two check episodes (student 4.8 ms / decision, teacher 1.9 ms) × committed
  dev episode lengths (M64 parents Normal 10,581, M56 v3-m3 Normal 8,804, M63 Easy 12,213 mean decisions): primary
  ≈ 0.65M decisions, ≈ 23 min wall on 2 cores; with Easy report-only ≈ 46 min (≤ 2 h).
- **Check attempts (all charged):** 4 runs of `checks`, 94,011 decisions in total. Attempt 1 (21,435): the student
  identity check also required the `.tsr` bytes → changed to report only (precedent above). Attempt 2 (29,706): the
  student child failed writing because attempt 1's files existed (writers open with mode x) — its full episode is
  charged at the worst case 20,015 by hand (`accounting_note`); the driver now clears the previous attempt's files.
  Attempt 3 (21,435): the seed scan found this task's own checks.json (which lists the block) → own dir excluded.
  Attempt 4 (21,435): PASS.

## Environment

Library `libtaisei_sim.so` sha256 c17253ca…a326 (build_rebuilt_sim.sh + shared SDL3 3.4.12, this session;
validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU, Python 3.13, 2 cores. Driver sha256 at preregistration: see
`SHA256SUMS.prereg` and the ledger event.

## Result (run 2026-12-04 04:15–04:48 UTC = 12:15–12:48 SGT; `result.json`)

**H66 SUPPORTED** (preregistered rule, T-20261128-199). All 64 primary episodes complete (rc 0), reported difficulty
[2] on every step of every episode, Bombs 0, fatal outward 0 (arm).

| Fresh seeds 44000–44015, Stage 1 Normal, 20k | C_N | D_N | S_N | dev (M64 / M56) C_N · D_N · S_N |
|---|---|---|---|---|
| E28r-48500 | 9 | 30 | 14,731.4 | 12 · 29 · 17,089.3 |
| E28r-48600 | 6 | 39 | 12,223.9 | 7 · 36 · 12,676.9 |
| E28r-48700 | 11 | 27 | 16,722.4 | 10 · 29 · 15,697.2 |
| **arm** | **26 / 48** | 96 | **14,559.2** (mean) | 29 / 48 · 94 · 15,154.5 |
| teacher v3-m3 | 2 / 16 | 45 | **9,284.4** | 2 · 46 · 9,521.8 |

Criteria: ΣC_N 26 ≥ 20 ✓; arm mean S_N / teacher S_N = 14,559.2 / 9,284.4 = **1.568** ≥ 1.25 ✓; C_N ≥ 5 on 3/3 ✓;
Bombs 0, fatal outward 0 ✓; difficulty 2 every step ✓. (FALSIFIED would need ΣC_N ≤ 12 or ratio < 1.10.)

**Report only.**
- Dev-vs-fresh gap (dev − fresh): 48500 C_N +3, S_N +2,358; 48600 +1, +453; 48700 −1, −1,025; arm C_N +3
  (29 → 26), S_N +595; teacher C_N 0, S_N +237. The fresh-seed arm is slightly below its dev numbers (expected
  regression after the dev-seed observation that prompted M66), still 1.57× the teacher.
- Teacher death points (M62 windows): the teacher is hit inside 3,240–3,260 on 16/16 fresh seeds and inside
  4,580–4,600 on 13/16 (its deterministic death points carry over to fresh seeds); the students are hit inside
  either window on **0/48** episodes and run past both windows on 48/48.
- Stage 1 **Easy**, same seeds (budget-limited as preregistered: seeds 44000–44011 ran for all three agents, 12 × 3 =
  36 episodes, 444,315 decisions; 44012–44015 skipped by the hard stop, in seed order): clears 11 / 12 / 12 of 12,
  deaths 13 / 4 / 9, Bombs 0, fatal outward 0 (48500 / 48600 / 48700). Incomplete by design, so no Easy aggregate
  over 16 seeds is claimed.
- Failed jobs 0; skipped jobs 12 (all Easy report-only, `hard_stop_or_easy_limit`).

**Decisions:** checks 94,011 (4 attempts) + run 1,085,400 (primary 641,085 + Easy report-only 444,315) =
**1,179,411** ≤ 1.2M hard stop. Run wall 32.8 min (primary 20.6 min), 2 cores, every process < 2 h, one native
init per process.

**Recompute:** `python research/rsi/m66_fresh_normal_transfer.py recompute
research/rsi/evidence/m66_fresh_normal_transfer_20261204` → result reproduced, 0 manifest mismatches. No dataset
is produced (evaluation only; no training or labelling), so there is no DATASET_CARD.

**Next (brief, SUPPORTED branch):** supervisor verifies, auditor (G5 a) before counting; then scoreboard + progress
report (verified improvement: Stage 1 Normal row, learned students clear Normal far above the teacher on fresh
seeds); M65 next. The block 44000–44015 is now a used replication block (never train on it).
