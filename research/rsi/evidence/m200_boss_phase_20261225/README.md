# M200 — the boss-phase / spell-card hit instrument

Lane A, brief `claude/taisei-rsi-worker-brief-20261225.md` § LANE A (supervisor Cycle 170). Report-only. Evaluation only, **no training and no new game**: every
decision of this task is an **open-loop replay** of one of M192's own committed MIX games (ledger T-20261128-650, the project's verified best whole game) with a
**read-only** boss observer attached.

**H200.** The fatal hits in Stages 5–6 are concentrated in a small number of boss attack phases, so a phase-targeted successor (M199) has a real target.

**Why now.** M196 (T-20261128-654) established that **319 of M192's 339 lost lives are lost at a boss** (S3 53/53, S5 104/108, S6 144/154). M195's CP0
(T-20261128-658) then showed that cancelling the whole alive-Bomb economy wins its lives in **Stages 3–4 (25 of 39)** and barely touches Stages 5–6 (12 of 39),
although those hold 116 of the remaining 135. Both point at late-game **hits**. But M199 cannot be *aimed*: the committed records carry only
`m97obs.boss_first_active_frame` — the first frame **any** boss (midboss included) was active — so midboss and boss cannot be told apart, let alone one attack
from another. M196 says so itself and records it as a finding. M200 closes that gap and costs no new game.

## Design

| | |
|---|---|
| Arm | one: M192's committed MIX games, replayed open-loop with the observer attached |
| Observer | the **pinned** `pickup_meter.make_meter_env` (M70's read-only subclass factory, M198's now-proven pattern) over `native_rl.env.TaiseiEnv`; this file adds only a boss-phase accumulator |
| Read-only gate | digest equality of the replay to the committed game at every stage start and end, the decision count, and M161's balance — **gating**, not assumed |
| Panel (CP1) | the same 12 games M198 replayed — the lowest four starts of each lineage: 48500/48600/48700 × 173192, 173198, 173204, 173210 — so supply and phase data sit on one panel |
| Step-0 game | 48500 / 173192 (105,078 decisions), M192's lowest-seed committed clear |
| Budget | step 0 ≤ 450,000 + CP1 ≤ 1,450,000; soft 1,750,000, hard 2,100,000; every shard replays ONE game with its own worst case (150,090) as its stop, `label_procs` 1 |
| Seeds | replays of M192's committed Lunatic starts 173192–173287 (evaluation only, **no new evaluation block**) + pipelines 190718–190723 (scanned strictly, claimed, unused — a replay plays no new seed) |

**Stopping condition (the brief's first question): ANSWERED — boss, attack and spell-card state is observable with NO pinned file edited.** The pinned
`native_rl.taisei_ffi.BossState` — part of the simulator ABI, reconstructed by patch 0001 `snapshot_boss()` — already carries `active`, `phase_index`,
`phase_type`, `attack_id`, `spell_id`, `spell_active`, `phase_start_frame`, `phase_end_frame`, `phase_timeout_frames`, `remaining_timeout_frames`,
`spell_failed`, `spell_captured`, `hp` and `max_hp`, and `native_rl.env.TaiseiEnv` already keeps the whole snapshot in `self.prev`.
`pickup_meter.make_meter_env` subclasses the env class and feeds every `(pre, post)` snapshot pair to a meter *after* `super().step(action)` returns, changing
nothing; `m161_one_credit.cmd_replay` imports `TaiseiEnv` from `native_rl.env` at call time, so rebinding that module attribute is enough. The pinned M97
observer (`m97_s3_clear_confirm.make_obs_class`) reads `st.boss.phase_index` and `st.boss.spell_captured` out of exactly the same struct and is the precedent.
**No hook, no layer, no edit, and no heuristic reconstructed from bullet patterns.**

## What a cell is

The brief's cell is `(stage, boss|midboss|none, attack index, spell?)`. Inside one stage the boss's own attack array fixes `phase_type` and `spell_id` for a
given `(role, attack index)`, so the 4-tuple collapses to the 3-tuple **`(stage, role, attack_index)`** and the spell flag travels beside it
(`cell_spell_consistent` asserts this per stage).

**Roles come from the Boss *object* lifecycle, not from a guess.** `snapshot_boss` sets `active = 1` exactly while `global.boss` is non-NULL, so a stage's
boss-active frames fall into contiguous **runs** separated by stretches with no boss at all. The run index within the stage names the role — run 0 = `midboss`,
run 1 = `boss`, run *k* ≥ 2 = `boss<k>` — and the number of runs per stage is **reported** so the labelling can be checked.

`phase_type` is the game's own `AttackType + 1` (patch 0001): 1 = `AT_Normal`, 2 = `AT_Move`, 3 = `AT_Spellcard`, 4 = `AT_SurvivalSpell`, 5 = `AT_ExtraSpell`,
0 = no current attack (`src/boss.h:42-50`; `ATTACK_IS_SPELL` = {Spellcard, SurvivalSpell, ExtraSpell}). An attack is a **spell** iff its `phase_type` ∈ {3, 4, 5};
`spell_active` (the game's own `ATTACK_IS_SPELL && attack_is_active`) and `spell_id` (the difficulty's `idmap` entry, 65535 = no spell info) are recorded beside
it and are expected to agree — **reported, never gating**.

## What a fatal hit is — M196's definitions exactly

Nothing about the hits is re-derived: they come from M192's own committed per-stage records.

* **HIT** = an alive→not-alive transition (`bomb.json: life_losses[] = {step, stock_before, bomb_active_before}`).
* **SAVED hit** = a Bomb requested while *not* alive, confirmed within the native death-bomb window (12 frames), that leaves the player alive
  (`m150.hit_anatomy`'s rule, reimplemented pure here as M196 reimplemented it). A saved hit costs a Bomb, not a life.
* **FREE hit** = an unsaved hit the engine never charged, in the stage's closing tail: the stage's unsaved hits exceed `end.deaths − start.deaths` by *k* and the
  last *k* are dropped (M196 measured that every such hit in these games is the last unsaved hit of a cleared Stage 3 at fraction ≥ 0.98).
* **FATAL HIT = LOST LIFE** = an unsaved hit that is not free. Fatal hits are attributed (gating); saved hits are attributed too and **reported**.

The observer supplies only **where** each step sits in the boss timeline. The cell of decision *k* is read from its **pre** snapshot — the state the player was
hit in — whose `logical_frame` is *k* + 1.

## Preregistered reading (frozen, T-20261128-661)

* **SUPPORTED** — all 12 games digest-equal, every fatal hit attributed, and the **top 3 `(stage, role, attack_index)` cells hold ≥ 25 %** of Stage 5 + Stage 6
  **boss-side** fatal hits → the instrument is usable and M199 has a target.
* **FALSIFIED** — the gate is clean and the top 3 cells hold **< 10 %** → the hits are spread too evenly for phase targeting to have purchase.
* 10–25 % → **INDETERMINATE** (the supervisor rules).
* **Any game not digest-equal → INDETERMINATE whatever the counts say** (M198's rule).

Boss-side = a boss or midboss was active at the hit. `none` is a legitimate cell (M196: ~20 of 339 lives are non-boss) and is reported, never counted in the
share's numerator or denominator. Ties among cells are broken by key, so the top 3 is deterministic.

**Mechanism check (REPORT, not GATE):** the observer's per-stage fatal-hit totals over the twelve games agree with M192's committed per-stage life counts
restricted to those games, and the boss-side share is compared with M196's 319/339.

## Step 0 (local, 48500 / 173192) — every condition a GATE

The brief's six, in its own order:

1. the replay's decision count equals M192's committed count for that game, and every per-stage death count and step count equals the committed game's;
2. `unexplained` empty and M161's balance clean;
3. boss-active frames > 0 in **every** stage (a silently-null hook cannot pass as "no boss anywhere");
4. ≥ 2 distinct boss attack indices observed in Stage 6;
5. every fatal hit in that game is attributed to exactly one cell (`none` is legitimate; no hit left unattributed);
6. step-0 spend ≤ 450,000.

Four this file adds, strictly stricter and disclosed in the preregistration:

7. the observed first boss-active `logical_frame` of **every** stage equals the committed `m97obs.boss_first_active_frame` of that stage — the sharpest available
   proof that the observer sees the same boss the committed records saw;
8. the per-stage timeline partitions `[0, decisions]` exactly once, so "attributed to exactly one cell" is a property of the record, not of the lookup;
9. the strict seed scan of 190718–190723;
10. the model gate and M192's own `SHA256SUMS` over all 12 panel games, plus `cp1_exact_matches_committed` (below).

## One budget disclosure, written before the preregistration

An open-loop replay's decision count is **fixed by the committed game**, so CP1's charge is known exactly ex ante: the sum of the twelve committed games' own
counts, **1,255,354** (M198 charged exactly that on this panel), inside the brief's 1,450,000. The shard **stop** stays the game's own worst case (150,090,
standing rule 2, so no replay can be refused mid-flight), and that is 45,012 more than the longest of the twelve games — so the hypothetical of all twelve
stopping at once (450,000 + 1,801,080 = 2,251,080) would exceed the 2,100,000 hard stop. The budget is therefore read against the **exact** charge, and `fits`
reports how many **failed** replays the hard stop still absorbs (9 at step 0's full allowance). Nothing is relaxed: if more than that failed, the task stops and
wakes the supervisor rather than exceeding the hard stop, and `cp1_exact_matches_committed` is a step-0 GATE so the figure cannot drift from the committed games.

## M198's two pinned lessons

* `cmd_runner` builds the **whole-game** library with `g61.game_library(a)` — the workflow's pinned library has no `taisei_sim_next_stage`, and M198's first CP1
  run died in 0.3 s on all twelve shards for exactly this.
* No `git stash --include-untracked` is run at any time (it killed M198's step-0 attempt 2 while a replay was live).

## Scope

**M200 is the instrument only.** It builds no policy, no reward term, no pickup layer and no part of M199. The deliverable is one measurement event plus a ranked
paragraph naming the two or three phases M199 should attack; M199 itself is the supervisor's to shape from this output.

## Files

| path | what |
|---|---|
| `../../m200_boss_phase.py` | the driver (modes: `replay`, `local`, `step0`, `m200-cp1`, `stops`, `seed-scan`, `collect`, `recompute`) |
| `../../test_m200_boss_phase.py` | the pure tests (no simulator, no model, no network) |
| `checks/checks.json` | step 0: the stopping condition, the ten GATE conditions, the seed scan, the model and manifest gates, the budget |
| `checks/phase/` | the step-0 observer and replay records |
| `cp1/phase/` | the twelve CP1 observer and replay records |
| `result.json` | the verdict under the frozen reading, the per-game attribution and the report-only tables |
| `recount/raw_recount.py` | the independent stdlib recount (`python3 -I`, imports no project module), asserting exactly the driver's gating set |
| `SHA256SUMS` | the manifest over every file here |

## Result

*(written by `collect` once all twelve replays are committed)*
