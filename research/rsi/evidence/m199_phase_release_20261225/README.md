# M199 — the phase-targeted Bomb release over M195's DBONLY guard (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261225-b.md`, LANE A (supervisor Cycle 171). Driver `research/rsi/m199_phase_release.py`; 72 pure tests in
`research/rsi/test_m199_phase_release.py` (own process, like M195's). Two pinned files, **neither edited**: `m195_wg_dbonly.py`
(`0718da09…`) and `m200_boss_phase.py` (`b761223b…`).

**H199.** M195 (T-20261128-662, verified: 281 lives v M192's 339, L = 0.828909, clears 48/48) wins by holding **every** Bomb for the death-bomb window, yet
242 of its own 281 remaining lives are still lost in Stages 5–6, and M200 (T-20261128-663, verified) shows those deaths sit in a handful of **named boss
attacks** — 62 of its 65 boss-side fatal hits on **spell cards**. Releasing the guard on exactly those cells — and nowhere else — loses fewer lives than
M195's blanket hold, without losing clears.

## The stopping condition, answered first — **YES, with no pinned file edited**

`native_rl.taisei_ffi.BossState` (ABI v1, patch 0001 `snapshot_boss`) carries `active`, `phase_index`, `phase_type`, `spell_id`, `spell_active` …, and
`native_rl.env.TaiseiEnv._observe(snapshot)` is called with that snapshot on every reset and every step; the dict it returns **is** the observation the policy
and the Bomb guard see on the next decision (`step()` sets `self.prev = after` and returns `self._observe(after)`). A read-only subclass overriding `_observe`
therefore sees exactly the state of the decision about to be taken — and **the pinned M97 observer overrides that same method** and reads
`st.boss.phase_index` out of the same struct, in every one of these games already. This file adds that override to the env class `tsb.make_bomb_env` returns,
which is built **inside** `m98.cmd_episode` after every other layer is installed, so no module attribute is rebound at install time and the pinned TSKILL3
switch's `torch_ppo.TaiseiEnv is native_rl.env.TaiseiEnv` check is untouched. The guard itself sits where M194's already does: wrapped around the one pinned
call both children reach on every stage, `m152.install_hold`.

No bullet-pattern heuristic, no timer proxy, no reconstructed phase signal. `taisei_ffi.py`, `env.py`, the sim patch, the workflow's pinned library and
`full_stack.py` are untouched, and the reading is proven to be the same signal M200's observer reads by three **fail-closed** per-decision assertions:
`box.logical_frame == obs.logical_frame`, `box.active == obs.boss[0]` and `box.phase_type == obs.boss[4]` while the boss is active. The guard **raises**; it
does not count and continue.

## The arm

`wgdbt` = M195's arm with exactly one change: an **alive** Bomb request is **released** (not cancelled) iff a boss is active **and** the current
`(stage, role, attack_index)` cell is one of the three selected cells **and** the stock is ≥ 2. Every other alive request is cancelled exactly as M195 cancels
it; the not-alive (death-bomb) path is untouched. Roles are the Boss object's run index inside the stage, counted causally (run 0 = midboss, run 1 = boss),
which is M200's own `role_of` rule; `attack_index` is `BossState.phase_index`, as in M200. The guard writes `<prefix>.hold3.json`: every alive request with its
cell, stock and source; the cancelled and the released ones; the not-alive ones; the per-decision cell timeline as the same run-length record M200's observer
writes; and the box assertions' counters.

## Segments

| segment | what | panel | comparator |
|---|---|---|---|
| **CP1** (fit) | M200's committed observer, unchanged, on a **pure replay** of M195's own committed WGDB games | the **12** starts of M200's committed `per_game` | — |
| **CP2** (test) | the `wgdbt` arm played | the **36 held-out** starts of the shared Lunatic panel 173192–173287 | **M195's own committed WGDB games on those 36 starts**, paired, never replayed |

**Target-selection rule, frozen by the brief before CP1 ran** and applied mechanically: the top three `(stage, role, attack_index)` cells among Stage 5 + 6
**boss-side** fatal hits of the fitting set, ranked by fatal hits per 10,000 exposure frames (**exact Fraction**, never a rounded float), restricted to cells
with **≥ 3 fatal hits and ≥ 5,000 exposure frames**; ties by raw fatal count → lower stage → lower attack index. **Fewer than three qualify → stop and wake the
supervisor**; the restriction is not relaxed. The cells go into a `M199 target cells` ledger event **before CP2's first game**, and `cmd_runner` refuses a
counted game unless that event and the committed `cp1.json` selection agree exactly.

## Step 0, in two parts (each committed before the phase it gates)

* **Part A — gates CP1 (≤ 250,000).** One local observed replay of M195's committed WGDB game **48500 / 173192**. **PASS, 12 of 12 conditions, one clean
  attempt, 105,974 decisions = the committed count.** Digest-equal at every stage start and end; every per-stage death and step count equal; `unexplained`
  empty and M161's balance clean; boss-active frames > 0 in every stage; the timeline partitions `[0, decisions]` exactly once; the observed first boss-active
  logical frame **equals** the committed `m97obs.boss_first_active_frame` in all six stages (**2700 / 2701 / 2700 / 3200 / 2900 / 3800**); all 5 fatal hits and
  12 saved hits attributed, 0 unattributed; seeds 190724–190729 free (strict scan); the model gate and M195's own SHA256SUMS over all 12 fitting games; and the
  fitting set equal to M200's committed `per_game`.
* **Part B — gates CP2 (≤ 200,000).** One local `wgdbt` **pipeline** whole game 48600 / 190724 with a **plumbing** target set, proving the release fires in a
  selected cell and nowhere else. See `checks/checks_b.json`.

**The plumbing target set is not the counted one.** It is M200's own top three cells under the same frozen rule applied to its committed `exposure.json` —
`s6:midboss:a4`, `s5:boss:a3`, `s5:midboss:a0` — used on a **pipeline** seed to prove the plumbing, and never in a counted game.

## Budget

Soft **6,500,000**, hard **7,500,000**. Step 0 ≤ 450,000 (A ≤ 250,000 + B ≤ 200,000), CP1 ≤ 1,450,000 (its charge is known exactly ex ante: the twelve
committed games' own decision counts, **1,277,000**), CP2 ≤ 4,600,000, one replay ≤ 150,090. Every shard runs **one** game or replay with a stop equal to that
game's own worst case (150,090) and `label_procs` 1, so no game can be refused mid-flight; CP2's 36 games go out as **three waves of 12**. A phase whose
charged total would pass its cap is INCOMPLETE rather than cut.

### Written down before the preregistration and before any counted decision

* **Attempt 0 of Part B crashed in 1.9 s**, before a single frame was played: the first version of the cell box rebound `native_rl.torch_ppo.TaiseiEnv` at
  install time, which trips the pinned TSKILL3 switch's own `torch_ppo.TaiseiEnv is native_rl.env.TaiseiEnv` check (`e23_tskill3_aux.install_tskill3`,
  "torch_ppo.TaiseiEnv is already patched"). No episode was initialised, no frame was played and no game file was written, so it is **charged ZERO** exactly as
  M195's attempt 0 and M198's CP1 run 1 were; its budget file (which the pinned `run_checked` wrote at the worst case, 150,090) and its log are kept unchanged
  under `checks/crashed-attempt0/` as the evidence for that. **The fix moved the override to the env class `tsb.make_bomb_env` returns**, which is built after
  every other layer is installed; no rule, bar, seed, panel, threshold or budget changed, nothing had been preregistered and no counted game was played.
* **Step 0 is split in two parts**, each committed before the phase it gates, instead of the brief's single step 0. No check is dropped and nothing counted
  runs before its own gate: CP1 is a pure read-only replay of committed games and cannot depend on the arm's plumbing, and CP2 is the only phase that plays the
  arm. It also lets the twelve CP1 replays run on the runners while Part B's whole game plays locally.

## Files

```
checks/checks_a.json           step 0 Part A (gates CP1)
checks/checks_b.json           step 0 Part B (gates CP2)
checks/replay/                 Part A's observed replay of 48500 / 173192
checks/pipeline/               Part B's wgdbt pipeline game and its records
checks/crashed-attempt0/       Part B attempt 0 (1.9 s, no frame, charged zero) — budget file and log, unchanged
cp1.json                       the fitting segment: the gate, the cells table, the ranked qualifying cells and the SELECTED TARGETS
result.json                    the verdict over the 36 held-out pairs
recount/raw_recount.py         the independent stdlib recount (python3 -I; imports no project module)
recount/cp1_raw_recount.json   its CP1 output
recount/cp2_raw_recount.json   its CP2 output
SHA256SUMS
```

## CP1 — the fitting segment: **PASS**, and the selection is not close (T-20261128-665)

Twelve open-loop replays of M195's own committed WGDB games, all **digest-equal at every stage start and end**, each at exactly its committed decision count
(**1,277,000** over the twelve — the figure T-664 fixed ex ante, inside the 1,450,000 cap), M161's balance clean, `unexplained` empty, the timeline partitioning
`[0, decisions]` once per stage, and the observed first boss-active logical frame equal to the committed `m97obs.boss_first_active_frame` in every stage of
every game. **69 fatal hits, 178 saved, 0 free-tail**; every fatal hit attributed to exactly one cell, 0 unattributed. **49 of 69 had a boss actually active
(71.0 %) and 43 were on a spell card.** Fatal hits by stage **0 / 0 / 8 / 2 / 23 / 36**, boss-side **0 / 0 / 8 / 0 / 9 / 32**.

Five cells qualify under the frozen rule; the **top three are the targets**, and all three are spell cards:

| rank | cell | attack | spell_id | fatal | saved | exposure frames | fatal per 10k | M200's MIX arm |
|---|---|---|---|---|---|---|---|---|
| **1** | `s6:midboss:a4` | spellcard | 7 | **9** | 14 | 15,181 | **5.93** | 11 hits, 7.33 — also its first |
| **2** | `s6:midboss:a11` | spellcard | 19 | **7** | 11 | 18,323 | **3.82** | 6 hits, 3.76 — its fourth |
| **3** | `s5:boss:a3` | spellcard | 7 | **6** | 12 | 16,748 | **3.58** | 8 hits, 4.94 — also its second |
| 4 | `s6:midboss:a9` | spellcard | 15 | 7 | 13 | 21,372 | 3.28 | 6 hits, 3.25 |
| 5 | `s6:midboss:a10` | normal | — | 4 | 7 | 20,144 | 1.99 | 3 hits, 1.56 |

Third place is clear of fourth by 0.31 per 10k, so **no tie-break was needed**. `recompute` reproduces `cp1.json`; the independent stdlib recount asserts exactly
the driver's gating set and agrees **cell for cell** on every fatal count, every exposure figure, the ranked table and the selection (`driver_agrees.all` true).

### Why the re-derivation was necessary — one cell settles it

**M200's third MIX cell `s5:midboss:a0` has ZERO fatal hits on this arm**, over the same twelve starts and the same 12,492 frames of exposure. Two of M200's
three cells survive and `s6:midboss:a11` takes the third place instead. A target set copied from M200 would have aimed a third of the arm at an attack that
kills this arm not at all. That is exactly what the brief's "CP1 re-derives the cells on M195's OWN committed WGDB games" was for.

### What the arm cannot reach

`s5:none:a-1` — Stage 5's non-boss stretches — holds **14 of the 69** fatal hits, more than any boss cell, exactly as M200 found on the MIX arm. **20 of the 69
(29 %) are in non-boss stretches** and no boss-phase release can touch them; the frozen rule excludes `none` cells by construction.

## Step 0 Part B — **FAILED, and it caught a real defect in this task's own layer** (attempt 2, the run that matters)

The pipeline game itself is clean: 48600 / 190724 **cleared all six stages on one credit**, 105,010 decisions, chain / account / M161 balance clean, every
cleared stage genuine, the hand-over gate clean, both children reached on all six stages, the box assertions holding on **every** decision of every stage, and
its open-loop replay digest-equal (105,010 steps). Eight of Part B's ten conditions pass.

**Two fail, and they are the two that matter: `b4` (a release fired in a selected cell at stock ≥ 2) and `b5` (the mechanism gate).** No release fired
anywhere, in any stage, because **no alive Bomb request ever reached this file's guard**:

* this file's `play_stage` first called **M195's** `play_stage`, which installs **M194's threshold guard** (`ARM_OF[MIX]` = DBONLY) on the very same pinned
  `m152.install_hold` call this file wraps;
* the two wrappers nest, so M194's guard ends up **below** this one in the chain and cancels **every** alive request before the release rule can look at
  `st.pending`. The arm played as pure DBONLY and a release was impossible.

The committed records show it to the request. In Stage 6 of that game, `190729.hold2.json` (M194's record) reads **arm `dbonly`, threshold `None`, 927 alive
requests, all 927 cancelled**, 52 not-alive; `190729.hold3.json` (this file's record) reads **0 alive requests** and the same 52 not-alive ones. The stage's own
`bomb.json` logged **543 rule requests** and its `learned.json` **539** learned-head requests, and its `shield.jsonl.gz` has **721 rule-eligible rows**, so the
requests were certainly there to be seen.

**Fix (one line plus two regression tests, 74/74 pure tests):** `play_stage` now calls **M192's** stage directly — `_M192_PLAY`, the function M195 itself
captured at its import — so this file's guard is the only one on that pinned call. The new tests assert that `play_stage` calls `_M192_PLAY` and not
`_M195_PLAY`, and that after the wrapper and the pinned `full_stack.install` the Bomb-guard chain carries `ReleaseGuard` and **not** M194's `ThresholdGuard`.

**Part B must therefore be re-run on the fixed driver before CP2 may start, and that is a supervisor decision, not this run's**, because of the budget below.

### Budget, in plain sight

| | decisions |
|---|---|
| Part A (one clean replay) | 105,974 |
| Part B attempt 0 (crash before any frame) | 0 |
| Part B attempt 1 (charged failure, my sparse-checkout mistake) | 150,090 |
| Part B attempt 2 (game 105,010 + its replay 105,010) | 210,020 |
| **step 0 so far** | **466,084** against the brief's 450,000 (**+3.6 %**) |
| CP1 (the exact ex ante charge) | 1,277,000 of the 1,450,000 cap |
| a Part B re-run on the fixed driver would add | ≈ 210,020 → step 0 ≈ **676,104** |

The task's own budget still has room at the expected spend — 676,104 + 1,277,000 + 36 × ~107,000 + ~107,000 ≈ **5.9M** against the **6.5M** soft budget — but the
**worst case no longer fits**: 676,104 + 1,277,000 + 36 × 150,090 + 150,090 = **7,506,434**, which is 6,434 over the **7,500,000** hard stop. Nothing here is
relaxed on this run's own authority: the step-0 limits in the driver are unchanged, `checks_b.json` records a **failing** gate, and `cmd_runner` therefore
refuses every counted CP2 game.

## Result

_Pending: step 0 Part B must pass on the fixed driver, and CP2's 36 held-out pairs are not yet played._
