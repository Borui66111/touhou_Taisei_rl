# M70 (G6 LONG) — pickup meter + pickup bonus in the M63 anchored-PPO recipe (ARM vs trained CONTROL)

Brief: `claude/taisei-rsi-worker-brief-20261205.md` rank 1 (supervisor Cycle 35). Governance G6 long-range task.
Driver: `research/rsi/m70_pickup_ppo.py`, a thin wrapper around the byte-identical `m67_v4_demo_ppo.py`
(sha256 `1929dd1b…40f8`; only its CONTROL path is used) and through it the byte-identical `m61_stage3_ppo.py`
(sha256 `2cadecde…36f9`, the M61 / M63 anchored-PPO driver). New module: `research/rsi/pickup_meter.py`
(read-only, from `get_state`). Tests: `research/rsi/test_m70_pickup_ppo.py` (CI registered in both test steps).
No simulator patch; no core-module change.

## Preregistration (ledger T-20261128-214; written before any CP1 episode and any training phase)

**H70 (brief):** the students ignore items (no reward for them). A pickup bonus added to the M63 anchored-PPO recipe
raises confirmed item pickups on Stage 1 Easy by ≥ 25% over a trained CONTROL without losing clears. First progress
on P2 (strategy §1).

### Pickup meter (`pickup_meter.py`; source facts with file:line, Taisei public source at the sim-rebuild lock)
Per decision (one decision = one frame), from consecutive `get_state` snapshots:
- an item `spawn_id` present before and absent after the decision has **disappeared**. In `process_items`
  (src/item.c:255-374) an item leaves the list only when grabbed (src/item.c:316) or when it moves downward out of
  bounds (src/item.c:367, src/item.c:218-226);
- a disappeared item is **collected** iff at its last sighting `attracted = 1` (the game's `auto_collect != 0`,
  src/sim/taisei_sim.c:789; attracted items fly to the player, src/item.c:195-196) **or** its last-seen distance to the
  player (player position of the last-seen snapshot or of the snapshot where it vanished, whichever is closer) is
  ≤ the game's instant-collection radius **ITEM_GRAB_RADIUS = 10 px (src/item.c:17-20)**; otherwise **lost**.
  (Reimu's attraction radius PLR_PROP_COLLECT_RADIUS is 30 unfocused / 60 focused, src/plrmodes/reimu.c:36-37: items
  inside it become `attracted`, so they are covered by the first rule.)
- **Written deviation from the brief's wording (found in the source before any episode):** the brief's third
  disjunct "`collect_frame ≥ 0`" is not used. The game sets `collecttime = 0` for every new item (src/item.c:143)
  and keeps it after a released attraction (src/item.c:309-313), so `collect_frame ≥ 0` is true for every item and
  would count every lost item as collected.
- Counted by class (obs_tskill3 classes): point = types {1 PIV, 2 POINTS}, power = {3 POWER_MINI, 4 POWER},
  other = the rest (src/item.h:21-30). Episode fields: `confirmed_item_pickups` (all collected), `point_pickups`,
  `power_pickups`, `other_pickups`, `items_lost`, + by type, + y-band (above / below the auto-collect line
  y < 560 / 3.5 = 160, Reimu PLR_PROP_POC src/plrmodes/reimu.c:43-44; src/item.c:294-296). Wired into the eval path:
  `competence_eval.report_metrics` receives the integer `confirmed_item_pickups` per episode.

### CP1 power-consistency rule — written interpretation (decided before any CP1 episode)
The brief's (a) says "Σ `pickup_value` of the collected power items = Δ`stored_power`". In the source `pickup_value`
is the 0.1–1.0 collect value (src/item.c:239-243, ITEM_MIN/MAX_VALUE src/item.h:109-110), not a power amount: a
grabbed ITEM_POWER adds POWER_VALUE = 5 and an ITEM_POWER_MINI adds POWER_VALUE_MINI = 1 to `power_stored`
(src/item.c:323-333, src/item.h:106-107), clamped to [0, 600] (src/player.c:131-134, PLR_MAX_POWER_STORED
src/player.h:33). The literal formula therefore cannot hold, so the gate uses the source's per-type power value:
**Σ (5 × #ITEM_POWER + 1 × #ITEM_POWER_MINI collected) = Δ`stored_power`**, on every decision where ≥ 1 power item
is counted collected, the player is alive before and after, `deaths` is unchanged and `stored_power` < 600 before
and after; threshold **≥ 99%** of those decisions pooled (brief). The literal Σ `pickup_value` match is reported only.
Pre-preregistration pipeline check (seed 96650, 3,000 decisions): 20/20 eligible decisions consistent under the
source rule, 0/20 under the literal rule.

### Design (both arms; M63 recipe = `m61.cmd_phase` unchanged)
- **Parents:** the three E28r children `evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt`
  (sha256 = M63 SHA256SUMS, checked).
- **Recipe:** TSKILL3 v1, reward v2.1, γ 0.999, GAE 0.95, entropy 0.01, lr 1e-4, rollout 512, fresh Adam in process
  0 and restored across later processes, critic warm-up 25,088 (Stage 3) sharing process 0, 25,088 PPO decisions per
  phase, phases alternate **Stage 3 Easy (even) / Stage 1 Easy (odd)** (difficulty passed explicitly and checked at
  every reset and pre-step state, fail closed; M67's check), training caps 10k / 20k, aux CE λ 1 toward v3.1
  (Stage 3) / v3-m3 (Stage 1), aux buffer 200k FIFO from the lineage's M54 aggregate (`m61.cmd_rebuild`, replayed,
  0 digest / label mismatches), aux RNG `default_rng([p, j])`, wall mask on, skills NONE, one native init per process.
- **Torch seeds:** 100 p + j + **1,000,000** (M63's formula; M63 used the same with other game seeds), paired across
  arms.
- **Length — written before any training:** phase indices **0–5** (warm-up + 6 PPO phases, 175,616 decisions per
  chain, 3 Stage 3 + 3 Stage 1 phases). The brief's CP2 line is ≤ 2.5M including validation; the 12-phase length
  (326,144 per chain, 1.957M for 6 chains) plus the aux rebuild (450,000) is already 2.41M before validation, so the
  M67/M68 CP2 length (also M71's) is used.
- **CONTROL (`ctrl`)** = the recipe exactly. **ARM (`pick`)** = the recipe + **β = 30** reward units (alive-frame
  units, before `reward_scale` 0.01 → **+0.30 per collected item**, any type) per collected item, from the meter on the
  training env's own consecutive snapshots. β = the reward of 30 alive decisions under the M63 reward (30 × 1.0),
  capped at 0.1 × the per-hit penalty magnitude (0.1 × 300 = 30) → 30. The bonus is added to the returned reward and
  logged as reward component `pickup`; CONTROL's returned tuple is untouched (meter telemetry only).
- **Seeds (scan in `checks/checks.json` → `seed_scan`):** rollout **92000–92999 (48500), 89000–89999 (48600),
  84000–84999 (48700)**: the brief's suggested 93000+ / 94000+ overlap M64's used block 93100–94099 (180 / 4 seed
  integers in committed evidence, ledger T-20261128-197), so the next free 1,000-blocks with 0 overlaps were taken.
  Validation: Stage 1 Easy **96400–96403** (20k), Stage 3 Easy **96500–96503** (10k). Meter check: **96600–96603**
  (Stage 1 Easy 20k). Pre-preregistration check: 96650. All 0 overlaps with committed evidence (seed-named keys of
  5,866 files), the ledger and every used block. Dev 42152–42167 only at CP3; sealed 43000–43099 never.

### G6 checkpoints (pass thresholds fixed now; brief verbatim except the two written interpretations above)
| CP | Run | Content | Pass threshold | Budget |
|---|---|---|---|---|
| 1 | 1 | Meter ground truth: the 3 parents on 96600–96603 (Stage 1 Easy 20k, deterministic, mask on) + 1 meter replay of each episode (executed moves replayed from the seed through the plain env) | (a) power consistency (rule above) on ≥ 99% of eligible decisions (pooled); (b) 0 collected items with last-seen distance > 2 × 10 px and `attracted = 0` (`collect_frame < 0` never occurs, src/item.c:143); (c) episode and replay give identical counts (by class + type), identical per-decision rows (sha256) and the same final digest, 12/12; (d) parents' pooled pickups ≥ 1. Point-item score consistency report only | ≤ 0.5M |
| 2 | 1 | ARM and CONTROL × 3 lineages, phases 0–5 (above), then validation of the 6 phase-5 children on 96400–96403 (S1 Easy 20k) + 96500–96503 (S3 Easy 10k) and of the 3 parents on 96500–96503; commit model + Adam + `cp2.json` | ARM pooled S1 val pickups ≥ **1.15 ×** CONTROL **and** ARM S1 val clears ≥ CONTROL − 1 (of 12) **and** no ARM lineage with S3 val mean alive S (truncation = 10,000, `m61.episode_value`) < **0.80 ×** its parent's | ≤ 2.5M (incl. the aux rebuild 450,000) |
| 3 | 1 or 2 | Dev eval: ARM + CONTROL (phase-5 children) + parents, Stage 1 Easy, 16 dev seeds 42152–42167, 20k, mask on, deterministic, difficulty checked every step, meter on. Parents' dev games must be deterministic re-runs of M63's (equal clears / deaths per seed) | final criteria | ≤ 2.0M |

CP1 or CP2 FAIL → stop, commit, wake the supervisor. One `kind=measurement` event per CP. CP1 FAIL caused by a meter
bug → fix the meter definition only (new preregistration event, same thresholds), else stop (brief fallback).
Total **≤ 5.0M decisions** (checks + rebuild included), **≤ 2 worker runs**, finish by **2026-12-07 08:00 SGT**;
jobs ≤ 4 h, processes < 2 h, whole native run ≤ 3.5 h. Resumable state: model + Adam per phase (phase-5 committed),
step logs + label files (committed), aux buffer rebuilt by deterministic replay. CP3 orchestration (dev episodes,
aggregation, verdict) may be added in run 2 as new functions with tests; nothing above changes.

### Final criteria (brief verbatim; dev 42152–42167, Stage 1 Easy, pooled over 3 lineages; P = confirmed pickups)
- **SUPPORTED** iff ARM ΣP ≥ 1.25 × CONTROL ΣP **and** ARM ΣP ≥ 1.25 × parents' ΣP **and** ARM > CONTROL on ≥ 2/3
  lineages **and** survival guard: ARM ΣC ≥ 46/48 and ΣD ≤ max(CONTROL ΣD + 5, 24); Bombs 0; fatal outward 0.
- **FALSIFIED** iff ARM ΣP ≤ 1.05 × CONTROL ΣP, or ARM ΣC ≤ 43/48.
- Else **INDETERMINATE** (incl. guard failure with the pickup gain met). Any incomplete candidate → INDETERMINATE;
  a G6 stop → INDETERMINATE (or FALSIFIED if the final criteria can no longer be met).
- SUPPORTED + no BLOCKING audit → verified improvement (auditor first, G5 a). No checkpoint promotion.
- `m70_pickup_ppo.final_verdict` implements these (tested).

**Report only:** pickups by type; Stage 3 pickups at validation; CONTROL vs parents; where pickups happen (y-band:
above / below the auto-collect line); training-rollout pickups per phase; point-item score consistency.
**Fallback (brief):** FALSIFIED → P2 needs an item-aware feature / teacher change; the supervisor re-plans.

### Checks before the preregistration (`checks/checks.json`)
**471,288 decisions** (charged to the 5.0M total; the 450,000 rebuild also to the CP2 line):
- pins: `m67_v4_demo_ppo.py` 1929dd1b…, `m61_stage3_ppo.py` 2cadecde… (byte-identical); parents' sha256 = M63.
- seed scan (`seed_scan`): every new block 0 overlaps (5,866 evidence JSON files, seed-named keys; ledger; used blocks);
  rejected 93000–93999 (180 overlaps) and 94000–94999 (4 overlaps) = M64's 93100–94099.
- aux rebuild of the 3 lineages' M54 aggregates (`m61.cmd_rebuild`, 18 × 25,000): 0 digest mismatches, 0 v3.1 label
  mismatches (450,000 decisions).
- meter pipeline check (parent 48500, seed 96650, Stage 1 Easy, first 3,000 decisions; `meter_check/`): 184 pickups
  (point 164, power 20), 121 lost; power rule **20/20** eligible decisions consistent (literal Σ `pickup_value` rule
  0/20); 0 impossible; point-item score report 50/50; replay of the executed moves: identical counts, per-decision rows
  and post states (0 mismatches over 3,000), same final digest. Attempt 1 of this replay crashed after stepping all
  3,000 decisions (a stopped episode's report has no `digest` → KeyError); charged, fixed, rerun (charged).
- smoke (`smoke_*`, parent 48500, seeds 47900+; process 0 Stage 3 Easy 1,024 warm-up + 1,024 PPO fresh Adam,
  process 1 Stage 1 Easy 2,048 PPO Adam restored): ARM twice identical (step logs, train logs, per-decision pickups,
  final model); in the first rollout (before any update) ARM and CONTROL take identical actions, see the same 916
  pickups, and the ARM's summed reward exceeds CONTROL's by exactly 0.30 × 916 = 274.8; on every ARM update the
  `pickup` component = 30 × that rollout's pickups; CONTROL has no `pickup` component; reported difficulty [[1], [1]],
  stage ids [[3], [1]], torch seeds 5,850,000 / 5,850,001, 0 TSKILL3 cache misses.
- **Observation that bears on the design (not changed; β is fixed by the brief):** in the smoke, Stage 3 rollouts
  collect ≈ 0.9 items per decision (1,917 in 2,048; mostly point-class items picked up in bursts of up to 44 per
  decision, i.e. drops of destroyed enemies attracted by the game), vs ≈ 0.09 on Stage 1 (177 in 2,048). With
  β = 30 the Stage 3 pickup term can exceed the survival term (1 per alive decision) many times over; this is a risk
  for the CP2 Stage 3 no-collapse rule, recorded here before any training.

Environment: library `0b405eb1…bfced` (build_rebuilt_sim.sh + shared SDL3 3.4.12; validate_rebuilt_sim PASS),
torch 2.9.1+cu128 CPU, Python 3.13.


## CP1 result (run 1, 2026-12-05; ledger T-20261128-215, kind measurement) — **PASS (4/4)**

`cp1/cp1.json`; the 3 parents on 96600–96603 (Stage 1 Easy, 20k, deterministic, mask on), each episode metered live
and again by a replay of its executed moves (`cp1/parent_<p>/s1_<seed>.*`).

| Threshold | Result | Pass |
|---|---|---|
| (a) power consistency ≥ 99% of eligible decisions (pooled) | **1,508 / 1,508 = 100%** (literal Σ `pickup_value` rule: 0 / 1,508, report only) | yes |
| (b) 0 impossible pickups (collected, not attracted, last-seen distance > 20 px) | **0** | yes |
| (c) episode vs replay identical (counts by class + type, per-decision rows sha256, post states, final digest) | **12 / 12** | yes |
| (d) parents' pooled pickups ≥ 1 | **12,550** | yes |

**Report only:** per episode 905–1,153 pickups (mean 1,045.8; point-class 87%, power 13%, other 0), 318–625 items
lost per episode; **0 pickups above the auto-collect line** (the parents never fly above y = 160); point-item score
consistency (Δscore ≥ Σ round(point_item_value × pickup_value) on decisions with a collected POINTS item, alive
before/after) 1,117 / 1,117 decisions; 12/12 clears, 6 deaths (`competence_eval.report_metrics`: 12 episodes,
`confirmed_item_pickups` 12,550, mean alive 12,126.2).
**Decisions:** CP1 **291,880** (12 episodes 145,940 + 12 replays 145,940) ≤ 0.5M. Wall 19:12–19:17 UTC.
Post-preregistration code change (report-only, disclosed): `cp1_finalize` passed episode frames instead of alive frames
to `report_metrics`' `mean_alive_frames`; fixed and the CP1 summary recomputed from the committed files (the gate
inputs are unchanged; `recompute` → cp1_reproduced).

## CP2 result (run 1, 2026-12-05; ledger T-20261128-216, kind measurement) — **FAIL (0 of 3 conditions)** → stopped

`cp2/cp2.json`. Both arms × 3 lineages, phase indices 0–5 (36/36 training processes rc 0; difficulty [1] reported in
every phase), then validation of the 6 phase-5 children (Stage 1 Easy 96400–96403 at 20k, Stage 3 Easy 96500–96503 at
10k) and of the 3 parents (Stage 3 seeds); 60/60 validation episodes rc 0; Bombs 0, fatal outward 0, difficulty
checked every step. Model + Adam state of every phase-5 child committed (`m70_<arm>_of_<p>/cp2_model_phase5.pt`,
`cp2_state_phase5.json`; sha256 in `cp2.json` → `training`).

| Condition | ARM (pick) | CONTROL (ctrl) | Pass |
|---|---|---|---|
| pooled S1 val pickups ≥ 1.15 × CONTROL | **11,739** | 12,827 → ratio **0.915** | **no** |
| S1 val clears ≥ CONTROL − 1 (of 12) | **10** | 12 | **no** |
| no ARM lineage with S3 val mean S < 0.80 × parent | 48500 **5,688.75** vs 0.8 × 5,902.25 = 4,721.8 (ok); 48600 **5,916.75** vs 0.8 × 7,856.5 = 6,285.2 (**collapsed**); 48700 **5,708.75** vs 0.8 × 8,103.5 = 6,482.8 (**collapsed**) | — | **no** |

Per candidate (S1 val pickups / clears / deaths; S3 val mean S):

| Lineage | CONTROL | ARM | Parent S3 |
|---|---|---|---|
| 48500 | 4,271 / 4 / 4; 7,098.5 | 3,559 / 2 / 9; 5,688.75 | 5,902.25 |
| 48600 | 4,317 / 4 / 2; 6,361.75 | 4,435 / 4 / 0; 5,916.75 | 7,856.5 |
| 48700 | 4,239 / 4 / 0; 6,547.0 | 3,745 / 4 / 3; 5,708.75 | 8,103.5 |

**Report only:**
- Training rollouts: the ARM did learn to collect more on **Stage 3** (phase 2 / 4 pickups 24,598 / 19,436 vs
  CONTROL 11,146 / 10,510 for 48500; 15,623 / 15,496 vs 12,212 / 11,439 for 48600; 11,914 / 17,458 vs 9,914 /
  10,022 for 48700) but at a survival cost (48500 Stage 3 training episodes: mean alive 1,803 / 2,601 vs CONTROL
  7,976 / 9,436 in phases 2 / 4); on Stage 1 its training pickups per phase were about equal to CONTROL's
  (≈ 1,900–2,500 per 25,088 decisions). The bonus summed to 3,574–8,389 scaled reward units per Stage 3 phase vs
  575–756 per Stage 1 phase: as recorded before training, the Stage 3 term dominated.
- Validation pickups were never above the auto-collect line (0 for every model); Stage 3 val pickups ARM 36,186 vs
  CONTROL 38,053 (pooled).
- CONTROL vs parents on Stage 3 val: 7,098.5 / 6,361.75 / 6,547.0 vs 5,902.25 / 7,856.5 / 8,103.5 (CONTROL 48600 and
  48700 are also below 0.80 × parent; the rule applies to the ARM only).
- **Decisions:** CP2 **2,032,541** (aux rebuild 450,000 from the checks + training 1,053,696 + validation 528,845)
  ≤ 2.5M. CP2 native run 19:18–21:15 UTC (1.95 h). M70 total **2,345,709** (checks 471,288 incl. the rebuild, CP1
  291,880, CP2 without the rebuild 1,582,541) of 5.0M; worker runs 1 of ≤ 2.
- Code: the CP2 orchestrator ran the preregistered driver (sha256 `bd04d9e8…`, = T-20261128-214 metrics); child
  processes started after 03:18 / 03:48 SGT loaded the file with two later edits that do not touch the phase or
  validation-episode paths (CP1 report-only fix above; an optional wall deadline for CP3 jobs, default off).

**Per the preregistration: CP2 FAIL → stop, commit, wake the supervisor.** No CP3 (dev) episode was run.
