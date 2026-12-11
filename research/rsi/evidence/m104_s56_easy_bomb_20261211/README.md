# M104 — Stage 5 + Stage 6 Easy first-capability probe with the fixed M98 Bomb rule (lane B, no training)

Brief `claude/taisei-rsi-worker-brief-20261211-b.md`, task M104 (rank 3, lane B, same session after M102; same design
as M103 with stages 5 and 6). Dispatched by the supervisor (Cycle 64, 2026-12-11 ~14:25 SGT). Driver
`research/rsi/m104_s56_easy_bomb.py`, tests `research/rsi/test_m104_s56_easy_bomb.py`.

**H104:** the COMBO + Bomb rule agent clears stages it has never trained on (Stage 5, Stage 6; Easy). One result per
stage: **M104-S5**, **M104-S6**.

## Code (no new episode code, no copy of the rule)
- **BOMB** episodes = the pinned M98 driver's episode child (`m98_shield_bomb.py` `f40ef906…` → M93's pinned child
  `3e2b8383…` + M97's read-only observer `dfb0df97…` + `tti_shield_bomb.py` `c3c14a5b…` Bomb env +
  `BombGuard(ExtGuard(h 30, fallback on))`); base COMBO = M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated)
  + S30F; Bomb iff shield reason `fallback` AND predicted first hit t ≤ 10 AND stock > 0 AND no Bomb active. Only
  module constants (task, out dir, child path, stage, Easy, group, seeds, checkpoint dir) and the seed gate are rebound.
- **NONE** episodes (report-only reference: policy alone, no shield, no Bombs) = the pinned `m89_hard_probe.py`
  child (`8235d43c…`) with its stage / difficulty / seed constants rebound and M97's observer underneath (M101's
  pattern).
- **Stage observer** (new, read-only, fail closed): a `TaiseiEnv` subclass recording the native `stage_id` at reset and
  at every observed snapshot, raising if it differs from the configured stage. It is slotted directly under M97's
  observer by rebinding `m97.make_obs_class` inside the child process (pinned file not edited) — in BOMB, NONE and
  replay children; output `<prefix>.stage.json`.
- Stage 5 / Stage 6, Easy (1), Reimu A, deterministic, 20k cap; value20 = 20,000 if cleared else alive frames.
- **Genuine clear** = `m98.genuine` (M97's checks; difficulty values == [1]; `no_bombs` waived for BOMB only) AND
  stage values == [stage] at reset and every step AND M97 final `stage_id` == stage.

## Step 0 (before the preregistration; `step0/step0.json`) — PASS for both stages, 67,277 decisions (local 2 cores)
Run while M102's CP1 runners worked (before the M104 START; disclosed).
- Pins OK; models 3/3 = M75 `SHA256SUMS`. **Seed scan** 125700–125899 free (49,426 seed-keyed integers; ledger seed
  keys / raw 6-digit text: no hit; no overlap with used ranges incl. M102's 125600–125699); lane B.
- **Stage 5, pipeline 125790 (lineage 48500):** `stage_id` 5 accepted; stage observer 5 at reset and at all 9,051
  (BOMB) / 2,202 (NONE) snapshots, M97 final stage_id 5; difficulty [1]. BOMB: game over at 9,050 frames (3 deaths),
  boss first active at frame 2,900 (max phase index 1), 32 fallbacks → 4 rule requests → 4 Bombs confirmed natively
  (report = observer = 4); NONE: game over at 2,201 frames. No clear → flags present and read 0 (episode_status 3,
  stage_clear 0, game_over 1) — disclosed. BOMB open-loop replay **digest-equal** (16763597204779825113, 9,050
  steps, 4 Bombs).
- **Stage 6, pipeline 125890 (lineage 48500):** `stage_id` 6 accepted; stage observer 6 at reset and at all 19,534 /
  7,911 snapshots, M97 final stage_id 6; difficulty [1]. BOMB: game over at 19,533 frames (3 deaths), boss first active
  at frame 3,800, **max boss phase index 9**, 70 fallbacks, none with t ≤ 10 → 0 Bombs (rule not triggered); NONE:
  game over at 7,910 frames. No clear → flags present and read 0 — disclosed. BOMB open-loop replay **digest-equal**
  (7123735846951439130, 19,533 steps).
- Note for the reader: a clear needs the stage finished within the 20k cap (`before_cap`). Stages 5 and 6 may be
  longer than Stage 3 (cleared at 16.7k–19.0k frames); the brief's 20k cap is kept unchanged.

## Preregistration (criteria verbatim from the brief, M103's design with stages 5 / 6; fixed before any counted episode)
- **Seeds (lane B):** CP1 val Stage 5 **125700–125707**, Stage 6 **125800–125807** (× 3 lineages); pipelines 125790 /
  125890 (step 0 only); CP2 dev **42152–42167** × 3 lineages, BOMB only, per passing stage. No sealed seed.
- **CP1 per stage** (runners, spec `m104-cp1-20261211`, one job per lineage with both stages; BOMB episodes first,
  then NONE (report-only, cut first); per-job hard stop 650,000 ≥ 32 × 20,015): BOMB 24 + NONE 24 per stage.
  **PASS iff BOMB ≥ 1/24 genuine clears** (≥ 2 = unambiguous → self-continue into CP2 for that stage; exactly 1 =
  borderline → stop and wake the supervisor). One CP1 measurement event per stage (`CP1-S5`, `CP1-S6`).
- **CP2 per passing stage** (spec `m104-cp2-20261211`; dev 42152–42167, BOMB 48; the child refuses dev seeds unless a
  succeeded CP1 measurement event for that stage with `cp1_pass` and `cp1_unambiguous` true is on the ledger):
  **SUPPORTED per stage iff dev ≥ 3/48 genuine AND the lowest-seed dev clear (ties: lowest lineage) replays
  digest-equal** (fresh process, open loop).
- **FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 20k mean < 1.20 × NONE CP1 20k mean.** Else INDETERMINATE. One
  result event per stage (**M104-S5**, **M104-S6**).
- **Report:** clears / deaths per lineage, Bombs per episode, death times k and boss phase, NONE numbers.
- **Budget:** ≤ 3.0M expected, hard stop 3.5M: step 0 ≤ 130,000 (used 67,277); CP1 3 jobs × 650,000; CP2 3 jobs ×
  330,000 per passing stage, launched only if decisions so far + (3 × 330,000 + 25,000) per stage ≤ 3,500,000.
- Environment: local library `332d836a…` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim
  PASS), torch 2.9.1+cu128 CPU, Python 3.13, Intel Xeon @ 2.30 GHz; runners use the pinned CI build, CPU recorded.

## CP1 result (`cp1.json`, `cp1/`) — Stage 5 borderline PASS (1/24) → stop for supervisor review; Stage 6 0/24 → **M104-S6 INDETERMINATE**
Spec `m104-cp1-20261211` → fan-out run **48739747083** (cp1-48500 Intel 6975P-C 13.9 min, cp1-48600 AMD EPYC 9V74
22.6 min, cp1-48700 Intel Xeon Platinum 8573C 17.2 min; 96/96 rc 0, nothing cut); collected with manifests checked.
Every episode (BOMB and NONE, both stages): stage observer == configured stage at reset and every step, difficulty
[1]; NONE 0 Bombs.
- **Stage 5:** **BOMB 1/24 genuine clear** (48700 / 125701: 19,373 frames, 1 death, 5 Bombs; WON, stage_clear 1) →
  CP1 PASS but **exactly 1/24 = borderline (preregistered) → stop, supervisor review**; no CP2 / dev episode. BOMB 20k
  mean **12,682.12** (11,303.62 / 13,589.12 / 13,153.62) vs NONE (report) **1,929.00** (2,240.12 / 1,669.12 / 1,877.75)
  → ratio 6.574 (falsifier not hit). NONE 0/24. Mechanism: 80 rule requests → 73 Bombs confirmed natively (3.04 per
  episode), 0 wasted; life losses 80 (21 with a fallback in the prior 30 decisions); death decision quartiles 5,158 /
  8,366 / 13,230; 46 of 80 life losses with the boss active (phase index 3: 14, 0: 10, 5: 8, 2: 6, 4: 4, 6: 4); max
  boss phase index reached 6. The one clear finished at 19,373 frames — 627 frames under the 20k cap.
- **Stage 6:** **BOMB 0/24** → CP1 FAIL; BOMB 20k mean **14,886.54** (15,310.38 / 16,125.12 / 13,224.12) vs NONE
  **3,900.54** (3,734.25 / 5,493.50 / 2,473.88) → ratio **3.817 ≥ 1.20 → not FALSIFIED → M104-S6 INDETERMINATE
  (final, preregistered rule)**. **5 of 24 BOMB episodes were still alive at the 20k cap** (48500 / 125801, 125805;
  48600 / 125801; 48700 / 125800, 125807; native status running, stage_clear 0, max boss phase index 8–10 — the final
  boss), and 4 more died after frame 19,000 at boss phase 8–9: under the brief's 20k cap a Stage 6 clear is probably
  not reachable at all (the cap, not the agent, may be the binding limit). 87 rule requests → 21 Bombs confirmed
  natively (66 requests not confirmed; cause not diagnosed, report only; 0 wasted); 68 life losses (9 with a fallback
  in the prior 30 decisions); 43 with the boss active (phase index 8: 11, 9: 6, 1: 6, 2: 6, …).
- `m104_s56_easy_bomb.py recompute` → cp1_s5_reproduced true, cp1_s6_reproduced true.
- **Decisions M104: 887,080** (step 0 67,277 + CP1 819,803) ≤ 3.0M.
