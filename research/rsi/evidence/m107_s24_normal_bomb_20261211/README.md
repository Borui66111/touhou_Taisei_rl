# M107 — Stage 2 + Stage 4 Normal first-capability probe with the fixed M98 Bomb rule (lane B, no training)

Brief `claude/taisei-rsi-worker-brief-20261211-c.md` task M107 (rank 3, lane B, same session after M105; supervisor
Cycle 65, dispatch Cycle 66): "Same design as M103 (BOMB vs NONE report, 20k cap) with **difficulty 2**". Driver
`research/rsi/m107_s24_normal_bomb.py`, tests `research/rsi/test_m107_s24_normal_bomb.py`.

**H107:** the COMBO + Bomb-rule agent clears Stage 2 and Stage 4 on Normal (difficulty 2), never trained on. One result
per stage: **M107-S2**, **M107-S4**.

## Code (thin wrapper, constants only; no pinned file edited)
- Wrapper over the **pinned M103 driver** `m103_new_stages_bomb.py` `d87ef01e…` (lane A's; never edited), which wraps
  the pinned `m98_shield_bomb.py` `f40ef906…` (pins m93 `3e2b8383…`, m97 `dfb0df97…`, tti_shield_bomb `c3c14a5b…`) for
  **BOMB** = COMBO (M75 index-107 per lineage, sha-gated) + S30F + the fixed M98 rule (Bomb iff fallback AND t_new ≤ 10
  AND stock > 0 AND no Bomb active), and the pinned `m89_hard_probe.py` `8235d43c…` for **NONE** (report only; the
  policy alone, no shield, no Bombs), plus M103's read-only fail-closed stage observer.
- Rebound M103 module constants: task / prereg mark / out dir / child path; **M103's difficulty constant (named `EASY`,
  used for every difficulty in its code) → 2 (Normal)**; groups `s2n` / `s4n`; val / pipeline seeds; scan block / used
  ranges; job names `m107-cp1/cp2-20261211`. M103's seed scan hard-codes its own task prefix, so the same rule is
  re-implemented on M107's block (own dirs / events skipped). Budget lines unchanged from M103.
- Normal (2), 20k cap, deterministic. **Genuine clear** = M98's reading of M97's checks (WON, stage_clear ≠ 0,
  game_over 0, frames < 20,000, practice 0, continues 0, stock config; Bombs allowed for BOMB; **difficulty values ==
  [2]**) AND stage values == [stage] AND M97 final stage_id == stage.

## Step 0 (before the preregistration; `step0/step0.json`) — PASS for both stages, 64,780 decisions (local 2 cores)
Run while M105's CP1 runners worked (disclosed; pipeline seeds only, not counted).
- Seed scan **126200–126399 free** (28,888 files, 51,093 seed integers; ledger seed keys / raw 6-digit text 0; no
  used-range overlap incl. M105's 126000–126199 and lane A's 130000–139999); lane B.
- **Stage 2 Normal** (pipeline 126290, lineage 48500, BOMB): stage 2 at reset and all 13,804 observed states;
  difficulty [2]; **cleared** at 13,803 frames, 0 deaths, 0 Bombs (0 fallbacks); native WON (status 2) / stage_clear 1
  / game_over 0 / stage_id 2 → genuine reading passes; boss first active at frame 2,701; open-loop replay
  digest-equal (8618296774165971845).
- **Stage 4 Normal** (pipeline 126390): stage 4 at reset and all 18,588 states; difficulty [2]; **cleared** at 18,587
  frames, 2 deaths, 1 rule Bomb (request at decision 2,905, confirmed natively), 11 fallbacks; native WON /
  stage_clear 1 / stage_id 4; replay digest-equal (8690937794573771674, 1 Bomb).
- Pipeline clears are plumbing only (not counted).

## Status (2026-12-11 ~18:00 SGT): step 0 only — **NOT preregistered, no counted episode**
Lane B stopped after M105's CP1-S5 borderline result (governance G7 2a: stop and wake the supervisor on a borderline
checkpoint), so M107 was not started in this session. Driver, tests and step 0 are committed so that a later lane-B
session can preregister M107 (criteria verbatim from brief 2026-12-11-c) and launch CP1 directly; the step-0 episodes
are on pipeline seeds only and are not counted. Planned preregistration (M103's design, difficulty 2): CP1 per stage
(runners `m107-cp1-20261211`, one job per lineage, per-job hard stop 520,000; BOMB S2, BOMB S4, then NONE, cut first)
val S2 126200–126207, S4 126300–126307 × 3 lineages; pass iff BOMB genuine ≥ 1/24 (and every BOMB reported clear
genuine), ≥ 2 unambiguous → CP2, exactly 1 borderline → stop; CP2 dev 42152–42167 BOMB 48 per opened stage (per-job
hard stop 590,000); SUPPORTED per stage iff dev ≥ 3/48 genuine AND the lowest-seed dev clear replays digest-equal;
FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 20k mean < 1.20 × NONE; else INDETERMINATE. Budget ≤ 3.0M, hard stop
3.5M (step 0 used 64,780).

## Preregistration (2026-12-11 ~18:35 SGT; lane B, supervisor Cycle 67, brief 2026-12-11-d rank 2 — M107 text = brief 2026-12-11-c verbatim)
Fixed before any counted episode (ledger experiment_plan "M107 preregistration", parent = the M105-S5 result event of
the same commit). Step 0 above (committed @ 165014e2) is unchanged; seed scan re-run right before this prereg:
block 126200–126399 still free (29,809 files, 51,579 seed integers; `step0/seed_scan.json` refreshed). Pins:
`pins.json` (m107 wrapper e1bb8f7d…, m103 d87ef01e…, m98 f40ef906…, m93 3e2b8383…, m97 dfb0df97…, tti_shield_bomb
c3c14a5b…, m89 8235d43c…).
- **Arms:** BOMB = COMBO (M75 index-107 per lineage 48500 / 48600 / 48700, sha-gated) + S30F + fixed M98 Bomb rule;
  NONE (report only) = policy alone. Normal (difficulty 2), 20k cap, deterministic.
- **CP1 per stage** (runners `m107-cp1-20261211`, one job per lineage, per-job hard stop 520,000; BOMB S2, BOMB S4,
  then NONE, cut first): val S2 126200–126207, S4 126300–126307 × 3 lineages (BOMB 24 + NONE 24 per stage).
  **Pass iff BOMB genuine clears ≥ 1/24** (and every reported BOMB clear genuine); **≥ 2 unambiguous → CP2** for that
  stage; **exactly 1 borderline → stop, wake the supervisor**.
- **CP2 per unambiguously passing stage** (runners `m107-cp2-20261211`, per-job hard stop 590,000; only after a
  succeeded M107 CP1 measurement event with `cp2_stages`): dev 42152–42167, BOMB 48.
- **SUPPORTED per stage iff dev ≥ 3/48 genuine AND the lowest-seed dev clear (ties: lowest lineage) replays
  digest-equal. FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 20k mean < 1.20 × NONE CP1 20k mean. Else
  INDETERMINATE.** Results M107-S2, M107-S4.
- Genuine = M98's reading of M97's checks (WON, stage_clear ≠ 0, game_over 0, frames < 20,000, practice 0,
  continues 0, Bombs allowed for BOMB, difficulty values == [2]) AND stage observer values == [stage] AND M97 final
  stage_id == stage.
- **Budget ≤ 3.0M incl. step 0 (64,780), hard stop 3.5M** = checks 100,000 + CP1 3 × 520,000 + CP2 3 × 590,000 +
  replays 2 × 25,000.

### Infra failure, CP1 attempt 1 (fan-out run 48762420493; no episode ran, 0 decisions)
All three lineage jobs exited rc 1 after 0.1 s with `pinned file changed: ['m103_new_stages_bomb.py',
'm107_s24_normal_bomb.py', 'm89_hard_probe.py', 'm98_shield_bomb.py']`: the prereg commit wrote `pins.json` with
the full pin list above, but the pinned M98 driver reads `pins.json` in this OUT_DIR as ITS pin file and accepts only
its own three keys (m93 / m97 / tti_shield_bomb). Fix (no code or criteria change): `pins.json` = exactly
`m98.pins()` (identical to M103's pins.json; the full pin list stays in this README); the failed runner outputs were
moved to `fanout/results/m107-cp1-20261211-attempt1-failed/`; the same spec is re-committed (attempt 2).
`SHA256SUMS.prereg` still records the prereg-time pins.json (disclosed).

## CP1 (val, Normal, 20k cap) — PASS, unambiguous for both stages → CP2 on stages 2 and 4
Fan-out run **48764549809** (attempt 2; cp1-48500 Intel 6975P-C 11.0 min, cp1-48600 Intel 6975P-C 11.3 min,
cp1-48700 AMD EPYC 9V74 14.2 min; 96/96 episodes rc 0, nothing cut); collected with manifests (`cp1/`, `cp1.json`;
`m107_s24_normal_bomb.py compute --cp1-only`). **967,184 decisions.**
- **Stage 2 Normal: BOMB 18/24 genuine** (48500 7 / 48600 6 / 48700 5), 18/18 reported clears genuine, mean 20k
  value 17,419.21, 34 deaths, 7 native Bombs, clear frames 12,430–15,038; NONE (report) 1/24, mean 8,069.88
  (BOMB / NONE 2.159).
- **Stage 4 Normal: BOMB 16/24 genuine** (3 / 5 / 8), 16/16 genuine, mean 17,564.08, 45 deaths, 13 Bombs, clear
  frames 15,809–19,280; NONE 0/24, mean 3,155.63 (5.566).
→ both ≥ 2/24 → unambiguous → CP2 dev 42152–42167 (BOMB 48 per stage), spec `m107-cp2-20261211`.

## CP2 (dev 42152–42167, Normal, 20k cap, BOMB 48 per stage) and result — **M107-S2 SUPPORTED, M107-S4 SUPPORTED**
Fan-out run **48769071003** (cp2-48500 Intel 6975P-C 20.0 min, cp2-48600 AMD EPYC 9V74 19.6 min, cp2-48700 AMD EPYC
7763 27.5 min; 96/96 episodes rc 0, nothing cut); collected with manifests (`cp2/`, `final.json`). **1,395,212
decisions.** Lowest-seed dev clears replayed open-loop locally (`replay/`, 29,985 decisions).
- **Stage 2 Normal dev: 33/48 genuine** (48500 12 / 48600 8 / 48700 13), 33/33 reported clears genuine, mean 20k
  17,265.38, 75 deaths, 6 Bombs, clear frames 12,531–15,532; lowest-seed clear **42152 / 48500 replays digest-equal**
  (13,944 steps, 1 death, 0 Bombs, won) → **SUPPORTED** (≥ 3/48 AND replay).
- **Stage 4 Normal dev: 29/48 genuine** (10 / 12 / 7), 29/29 genuine, mean 17,180.98, 95 deaths, 33 Bombs, clear
  frames 15,289–19,584; lowest-seed clear **42152 / 48600 replays digest-equal** (16,041 steps, 1 death, 1 Bomb, won)
  → **SUPPORTED**.
`m107_s24_normal_bomb.py recompute` → cp1 / final reproduced. **M107 decisions 2,457,161** (step 0 64,780 + CP1
967,184 + CP2 1,395,212 + replays 29,985) ≤ 3.0M. Disclosed: the S2 replayed clear used 0 Bombs.
