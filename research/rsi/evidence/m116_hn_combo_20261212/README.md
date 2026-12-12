# M116 — HN-107 vs B89 as the BOMB-stack base: Stage 3 Normal + first Stage 3 Hard probe (lane B)

Brief `claude/taisei-rsi-worker-brief-20261212-d.md` rank 2 (supervisor Cycle 76). Eval only, no training.
Driver `research/rsi/m116_hn_combo.py` (tests `test_m116_hn_combo.py`, CI-registered; fan-out allowlist `m116-cp1` /
`m116-cp2`, additive lines in `fanout/plan.py`).

## Design

- **Thin wrapper** over the pinned M113 driver `m113_b89_frontier.py` **11552eb2…** and through it the pinned M112 driver
  `m112_b89_combo.py` **4f580ac7…** (→ pinned m98 f40ef906…, tti_shield_bomb c3c14a5b…, m97 dfb0df97…, m93 3e2b8383…,
  m104 3dac7351…, m105 acf74bbc…). No pinned file edited. Episode / replay children = `m112.cmd_episode` /
  `m112.cmd_replay` unchanged; M112's learned-request layer is installed for BOTH arms (`m112.who_of` rebound so both
  M116 candidates are M112's learned arm, as in M115). Only constants / name bindings are rebound; M113's clears rules
  are reused with keys mapped (M113's arm under test = HN-107).
- **REF = B89** = M106 ARM-B index-89 (`m106_bomb_of_<p>`; M112's pinned sha AND the M106 runner manifest).
  **ARM = HN-107** = M110 HN index-107 (`fanout/results/m110-cp1-20261212/cp1-<p>/m110_hn_of_<p>/cp2_model_phase107.pt`;
  sha256 f3510b48… / 37059edd… / 671de96e… = the M110 runner SHA256SUMS; gated by sha). Both in the identical BOMB stack
  (S30F + pinned M98 rule + M112 learned-request layer, own skill head unforced).
- **Stages** (cap 20k; value = 20,000 on a clear else alive frames): `s3n` Stage 3 Normal (difficulty 2), val
  142000–142007; `s3h` Stage 3 Hard (difficulty 3), val 142100–142107. Pipelines 142990–142999 (step 0 only). Dev
  42152–42167 only in CP2 after an unambiguous CP1. Seed block **142000–142999** (lane B).
- **Genuine clear** = report cleared AND M97 observer final stage_clear 1, game_over 0, practice 0, continues 0,
  logical_frame < cap, unexplained-invulnerable 0, difficulty == [d], AND M104's stage check (M112's `genuine`).

## Criteria (brief 2026-12-12-d, verbatim)

- **CP1** val × 3 lineages, both arms, both stages (96 episodes). PASS iff pooled genuine clears ARM − REF ≥ +5 AND each
  stage ARM ≥ REF − 1; unambiguous iff pooled ≥ +8 AND each stage ARM ≥ REF. FALSIFIED at CP1 iff pooled ≤ 0. Else (pass
  not unambiguous, or miss with pooled > 0) → stop, wake the supervisor.
- **CP2** (only after an unambiguous CP1) dev × 3 lineages, both arms, both stages (192 episodes). **SUPPORTED** iff
  pooled genuine ARM − REF ≥ +8 AND each stage ARM ≥ REF − 2 AND all reported clears genuine AND the lowest-seed ARM dev
  clear per stage with ≥ 1 clear replays digest-equal. **FALSIFIED** iff pooled ≤ 0. Else INDETERMINATE.
- Report only: 20k means, Bombs by source, override rate, S3 Hard first-capability note (ARM or REF ≥ 3/48 genuine dev
  S3H clears with replay = candidate first Stage 3 Hard capability; counted only via the auditor). Mechanism check:
  shield override rate, boss-phase death share (M104 boss_at_death rows), learned-Bomb share.
- Fallback (brief): FALSIFIED → B89 stays the BOMB base for Stage 3; the HN gain is learned-only.

## Budget

≤ 5.5M, hard stop 6.5M. Step 0 ≤ 200,000; CP1 3 jobs × 640,480 (worst, 32 eps); CP2 3 jobs × 1,280,960 (worst, 64 eps);
replays ≤ 40,030 → worst 6,004,350. Per-job stops = worst case, so no episode can be cut.

## Step 0 — PASS (`step0/step0.json`; 79,248 decisions; local Intel Xeon, pinned math env)

- Pins: m113 11552eb2…, m112 4f580ac7…; model gates 6/6 (B89 = M112 pin + M106 manifest; HN-107 = pin + M110 manifest).
- Seed block 142000–142999 free (52,955 files / 62,886 seed integers). Three ledger text hits classified non-seed in the
  driver: T-195 / T-196 `decisions_checks` 142867 (decision counts), T-232 142030 = digits inside a sha256 hex string.
- **REF identity exact** vs the committed M112 CP1 B89 S3 Normal episode 48600/129205 (AMD EPYC 7763 runner): report,
  decisions, value, cap, model sha, trace, shield rows, Bomb record, learned record, M97 observer, stage record (9,202
  decisions, 1 Bomb).
- **Stage 3 Hard accepted:** difficulty 3 reported at reset and at every step (`difficulty_values` [3]) for ARM and REF
  on 142991; M104 stage check 3 at every snapshot; M97 observer final present (stage_clear 0, game_over 1, episode_status
  3, practice_mode 0, continues_used 0, difficulty 3, stage_id 3).
- Pipelines (lineage 48600, never counted): ARM S3N 142990 game over at 12,547 frames (learned 4 + both 1 Bombs
  confirmed); ARM S3H 142991 game over at 15,227 (learned 7 + rule 1); REF S3H 142991 game over at 7,249 (learned 2 + rule
  1). Learned skill == evaluate's masked argmax at every decision (mask taisei_skill_mask_v2_respawn). Replays
  digest-equal 3/3.
- Disclosed: the first step-0 evaluation reported pass false only because my clear-flag check read the observer's
  top-level keys instead of its `final` record (driver bug); fixed (`FLAG_KEYS` on `final`, plus final difficulty /
  stage_id) and re-evaluated on the same committed episodes (no episode re-run, no extra decisions).

## Preregistration

Ledger experiment_plan "M116 preregistration" (this commit); `SHA256SUMS.prereg` = the evidence at preregistration.
CP1 spec `fanout/jobs/m116-cp1-20261212.json` follows (3 lineage jobs, per-job stop 640,480).

## CP1 — **miss with pooled > 0 → INDETERMINATE at CP1 → stop for the supervisor** (`cp1.json`; `recompute --cp cp1` → cp1_reproduced true)

Spec `m116-cp1-20261212` → fan-out run **48930252442** (cp1-48500 AMD EPYC 7763 40 min, cp1-48600 AMD EPYC 9V45 27 min,
cp1-48700 Intel 6975P-C 30 min; 96/96 rc 0, nothing cut). Genuine val clears (24 per stage per arm):

| Stage | REF = B89 | ARM = HN-107 | 20k mean REF / ARM |
|---|---|---|---|
| S3 Normal 142000–142007 | 13 (2 / 3 / 8) | **18** (6 / 7 / 5) | 15,634.62 / **17,593.88** (1.125) |
| S3 Hard 142100–142107 | **3** (1 / 1 / 1) | 0 | **10,192.75** / 9,599.92 (0.942) |
| **pooled** | 16 | 18 | margin **+2** |

Rule: PASS needs pooled ≥ +5 ✘ (+2) AND each stage ARM ≥ REF − 1 ✘ (S3H 0 < 3 − 1). FALSIFIED needs pooled ≤ 0 ✘ →
**miss with pooled > 0 → stop, wake the supervisor** (preregistered). No dev episode played. All reported clears genuine
(13 + 18 S3N, 3 S3H).

Report:
- **First Stage 3 Hard clears ever observed: REF (B89-COMBO) 3/24 val** — 142101/48700 (lowest seed), one per lineage, at
  15,888 / 16,411 / 16,498 frames; all genuine (native WON, stage_clear 1, game_over 0, difficulty [3]). Val only; the
  capability rule needs ≥ 3/48 dev + replay.
- S3N: HN-107 ahead on 2 of 3 lineages (48500 16,556 vs 12,951; 48600 19,201 vs 13,953; 48700 17,025 vs 20,000 —
  B89 cleared 8/8 on 48700). Deaths 42 vs 52.
- Mechanism: shield override rate ARM vs REF S3N 2.5 % vs 3.4 %, S3H 4.6 % vs 6.1 %. Life losses with an active boss
  (M104 rows): S3N 27 of 43 vs 38 of 53; **S3H 42 of 75 vs 27 of 70** (mostly boss phase 1 in both). Natively confirmed
  Bombs (learned / both / rule): S3N ARM 72 / 10 / 19 vs REF 70 / 0 / 25; S3H ARM 95 / 2 / 8 vs REF 82 / 1 / 18. ARM S3N
  had 62 rule requests while dead (no-ops). Stay share S3N 0.714 vs 0.684, S3H 0.672 vs 0.670 (no freeze).

**Decisions M116:** step 0 79,248 + CP1 1,169,308 = **1,248,556** (≤ 5.5M; hard stop 6.5M).
