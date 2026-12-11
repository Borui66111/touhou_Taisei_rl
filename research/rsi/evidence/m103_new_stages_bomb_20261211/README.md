# M103 — Stage 2 + Stage 4 Easy first-capability probe with the M98 Bomb rule (lane A)

Brief `claude/taisei-rsi-worker-brief-20261211-b.md` task M103 (rank 2, lane A; supervisor Cycle 64). Driver
`research/rsi/m103_new_stages_bomb.py` — thin wrapper, constants only: BOMB = pinned `m98_shield_bomb.py` f40ef906…
(pins m93 3e2b8383…, m97 dfb0df97…, tti_shield_bomb c3c14a5b… in `pins.json`) with stage / difficulty / seeds rebound;
NONE (report-only; the policy alone, no shield, no Bombs) = pinned `m89_hard_probe.py` 8235d43c… with stage /
difficulty / seeds rebound; plus a read-only stage observer (native stage_id at reset and every observed state, fail
closed). No training, no tuning, no edit of a pinned file.

## Step 0 (before the preregistration; `step0/step0.json`) — PASS for both stages, 56,658 decisions
- Seed scan 135600–135799 free (25,270 files, 49,415 seed integers; ledger seed keys / raw text 0; no used-range
  overlap); lane A range.
- **Stage 2** (pipeline 135690, lineage 48500, BOMB): stage 2 reported at reset and all 12,985 observed states;
  difficulty [1]; **cleared** at 12,984 frames, 0 deaths, 0 Bombs (0 fallbacks); native final WON / stage_clear 1 /
  game_over 0 / stage_id 2 → genuine reading passes; boss first active at frame 2,701; open-loop replay digest-equal.
- **Stage 4** (pipeline 135790): stage 4 reported at reset and all 15,346 states; difficulty [1]; **cleared** at 15,345
  frames, 0 deaths, 0 Bombs (4 fallbacks, none with t ≤ 10 and a trigger); native WON / stage_clear 1 / stage_id 4;
  replay digest-equal. Pipeline clears are plumbing only (not counted).

## Preregistration (ledger `experiment_plan` "M103 preregistration", before any counted episode)
- **H103:** the COMBO + Bomb-rule agent clears stages it has never trained on (Stage 2, Stage 4; Easy).
- **BOMB** = COMBO (M75 index-107 per lineage, sha-gated) + S30F + the fixed M98 rule (Bomb iff fallback AND
  t_new ≤ 10 AND stock > 0 AND no Bomb active). **NONE** (report only) = the policy alone. Easy (1), 20k cap,
  deterministic.
- **Genuine clear:** M98's reading of M97's checks (WON, stage_clear ≠ 0, game_over 0, frames < 20,000, practice 0,
  continues 0, stock config, difficulty [1]; Bombs allowed for BOMB) AND stage values == [stage] AND observer final
  stage_id == stage.
- **CP1 per stage** (runners `m103-cp1-20261211`, one job per lineage, per-job hard stop 520,000; order: BOMB S2, BOMB
  S4, then NONE S2, NONE S4 — NONE is cut first): val S2 135600–135607, S4 135700–135707 × 3 lineages; BOMB 24 + NONE
  24 per stage. **Pass iff BOMB genuine ≥ 1/24** (and every BOMB reported clear genuine); **≥ 2 = unambiguous** →
  CP2 in this session; exactly 1 = borderline → stop for that stage and wake the supervisor. The CP1 measurement event
  lists `cp2_stages` (unambiguous stages); dev episodes are gated on it.
- **CP2 per opened stage:** dev 42152–42167, BOMB only, 48 episodes (runners `m103-cp2-20261211`, per-job hard stop
  590,000).
- **SUPPORTED per stage** iff dev BOMB genuine clears ≥ **3/48** AND the lowest-seed dev clear (ties: lowest lineage)
  replays digest-equal. **FALSIFIED per stage** iff CP1 BOMB **0/24** AND BOMB CP1 20k mean < **1.20 ×** NONE CP1 20k
  mean. Else **INDETERMINATE**. One result event per stage (M103-S2, M103-S4).
- **Report:** clears / deaths per lineage, Bombs per episode, death steps, boss reached, clear frames, NONE numbers.
- **Budget:** ≤ 3.0M expected, hard stop 3.5M = checks 0.1M (used 56,658) + CP1 3 × 520,000 + CP2 3 × 590,000 + replays
  2 × 25,000.

## CP1 — **PASS, unambiguous for both stages** (`cp1.json`; fan-out run 48729638824: AMD EPYC 7763 / 9V45 / 9V45, 96/96 + 96/96 episodes rc 0, nothing cut; 1,158,507 decisions)
| Easy, val × 3 lineages | BOMB genuine clears (48500/48600/48700) | BOMB 20k mean | BOMB deaths / Bombs | NONE (report) clears, mean, deaths |
|---|---|---|---|---|
| Stage 2, 135600–135607 | **24/24** (8/8/8) | 20,000.00 | 16 / 3 | 11/24, 14,339.67, 56 |
| Stage 4, 135700–135707 | **20/24** (6/8/6) | 18,867.88 | 32 / 6 | 0/24, 7,285.92, 72 |
- Every BOMB reported clear genuine (M97 checks + stage values == [stage] + final stage_id); clear frames S2 12,083–14,652,
  S4 15,369–18,688; every BOMB episode reached the boss. → `cp2_stages` = [2, 4] → CP2 dev in this session.

## CP2 + results — **M103-S2 SUPPORTED, M103-S4 SUPPORTED** (`final.json`; `recompute` → cp1 / final reproduced)
Dev 42152–42167 Easy, BOMB only, 3 lineages; spec `m103-cp2-20261211` → fan-out run **48733649373** (AMD EPYC 9V74
14.4 min / Intel 6975P-C 13.0 min / AMD EPYC 9V74 21.6 min); 96/96 rc 0, nothing cut; 1,413,794 decisions.
| Easy, dev 42152–42167 × 3 | genuine clears (48500/48600/48700) | 20k mean | deaths | native Bombs |
|---|---|---|---|---|
| **Stage 2** | **47/48** (16/15/16) | 19,791.21 | 35 | 0 |
| **Stage 4** | **38/48** (12/15/11) | 18,870.56 | 67 | 12 |
- All reported clears genuine (M97 checks + stage values == [stage] + final stage_id); clear frames S2 11,991–14,741,
  S4 14,824–18,311; every episode reached the boss; unexplained-invulnerable frames 0 in all M103 episodes.
- **Replays (lowest-seed dev clear, open loop, fresh process): S2 42152 / 48500 digest-equal** (13,229 steps, deaths 1,
  won); **S4 42152 / 48600 digest-equal** (16,797 steps, deaths 0, won). Disclosed: both replayed clears used 0 Bombs
  (the Bomb replay path was verified with Bombs in M98 / M99 checks and replays).
- → **SUPPORTED for both stages** (≥ 3/48 + replay). First Stage 2 and Stage 4 capabilities (Easy) — stages never used
  in training. Note for interpretation: Stage 2 dev used 0 Bombs and the policy alone (NONE) cleared Stage 2 val 11/24,
  so the Stage 2 capability is mostly policy + shield; Stage 4 NONE val 0/24.
- **Decisions M103 2,658,985** (step 0 56,658 + CP1 1,158,507 + CP2 1,413,794 + replays 30,026) ≤ 3.0M.
