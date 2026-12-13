# M126 — Bomb-rule decoupling on the S5/S6 frontier stack (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261214.md`, lane B section 1 (supervisor Cycle 89). Driver
`research/rsi/m126_bomb_decouple.py` (+ `test_m126_bomb_decouple.py`). Eval only, no training.

**H126:** under the combined fork (M121) the M98 Bomb rule reads the comb guard's row and Bombs move to the rule
(M121 S6E val rule / learned 125 / 11 vs fork2 22 / 61; M124: all 10 trapped S6 deaths in boss phase 11 with stock 0).
Feeding the M98 rule trigger the fork2 guard evaluation (as in the verified M119 stack) while the shield still chooses
moves on the comb TTI keeps the perception gain and saves Bomb stock for the late S6 boss phases → higher S6E survival
and clears.

## Step 0 — what the M98 rule reads (documented in code: `rule_reads_guard_row`, checked in `checks/checks.json`)

The pinned `tti_shield_bomb.BombGuard.__call__` (c3c14a5b…) calls its inner guard, then

```python
row = self.inner.rows[-1]
...
stock, active = obs_stock(obs), obs_bomb_active(obs)
if st.enabled and bomb_rule(row[ROW_FALLBACK], row[ROW_T_NEW], stock, active):   # ROW_FALLBACK 5, ROW_T_NEW 4
```

`bomb_rule(fallback, t_new, stock, bomb_active)` = fallback AND t_new ≤ T_BOMB (10) AND stock > 0 AND no Bomb active.
So the rule reads exactly two **guard-row** fields — col 5, the fallback flag (`shield_action_ext` reason ==
'fallback': no valid action is free of a predicted hit within 30 frames) and col 4, `t_new` (the played fallback action's
predicted first hit) — plus two observation fields (Bomb stock `player[6]`, `bomb_active` `skill_state[7]`). Under
M121 the inner guard is `m121.install_comb`'s CombGuard, whose rows `[move, a, over, t_chosen, t_new, fallback]` come
from `tti_shield_ext.shield_action_ext` on the **comb** TTI; CombGuard already evaluates the same function on the
fork2 TTI (`substitute_tti(x, first_f2)`) and on v1, in that order, for its report counters. M112's learned layer
(`LearnedBombGuard`, a BombGuard subclass) only injects a learned Bomb when the rule did not request one and reads no
guard field. **The rule reads the guard row as the brief describes → the experiment proceeds.**

## Arms (identical model and stack, one variable)

* **ARM1** = M121 ARM exactly (`m126_a1_of_<p>`): LATE-107-COMBO + S30F guard on the comb TTI + pinned M98 rule
  reading that guard's row + M112 learned layer.
* **ARM2** (`m126_a2_of_<p>`) = ARM1 + `install_decouple`, in that episode process only:
  * `tti_shield_ext.shield_action_ext` is wrapped by a pure recorder (same arguments, same return value) so the three
    evaluations CombGuard already makes per decision are visible; a CombGuard subclass checks there are exactly 3 per
    decision and that the first equals the row it appended (fail closed);
  * `tti_shield_bomb.bomb_rule` (looked up by BombGuard at call time) is replaced by a function that checks its
    arguments equal the comb row of the same decision (fail closed) and returns the **unchanged pinned `bomb_rule`
    evaluated on the fork2 evaluation's (fallback flag, t_new)** with the same stock / bomb_active.
  * The executed move, overrides, guard rows, learned layer and everything else come from comb. Record
    `<prefix>.decouple.json`. BombGuard's own `bomb.json` `requests` keep the comb row's t_new in column 3 (report
    only; column 0, the decision index, is what M112's `bombs_by_source` uses) — the decouple record holds both.
* **A2F2** (step 0 only): ARM2's wrapper with `tti_fork_comb` tele=False (move TTI = fork2) → must equal the committed
  M121 CP1 REF (fork2) episode.
* Both arms carry a read-only report observer `<prefix>.phase.json` (decision index and Bomb stock at every change of
  native boss active / phase_index); the ARM1 identity checks show it changes nothing.

## Seeds

Lane B block 160000–169999; this task **162000–162999** (scan: no file / ledger-key hit, no USED overlap; four exact
ledger *text* hits that are not seeds are excused by event, value and location and disclosed:
T-20261026-41 162246 inside an E4 artifact sha256; T-20261128-77 162396 = metrics.decisions_per_candidate.e9_off_of_48600;
T-20261128-235 162654 = metrics.checks_decisions; T-20261128-247 162722 = metrics.decisions_cp1). Val S5E
162000–162007, S6E 162100–162107 (30k cap), S3N 162200–162207 (20k); pipeline 162990 / 162991 / 162992. Dev
42152–42167 in CP2 only (ARM2; ARM1 only in the identity gate). M121's 146000 / 146100 / 146200 only as identity re-runs
of committed M121 episodes. No sealed seed.

## Step-0 checks — PASS (`checks/checks.json`; 200,464 decisions ≤ 300,000; local 2 cores, Intel Xeon, pinned math env ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41; library fb14e16b…, build_rebuilt_sim.sh + shared SDL3 3.4.12, validate_rebuilt_sim PASS; torch 2.9.1 CPU, Python 3.13.18)

* **Rule fields** (`rule_reads_guard_row`): BombGuard reads `self.inner.rows[-1]` cols 5 / 4 and the observation's
  stock / bomb_active; `bomb_rule` is a module-global lookup; CombGuard's row = the comb `shield_action_ext` call;
  CombGuard's evaluation order = comb, fork2, v1. → true.
* **ARM1 identity exact** vs the committed M121 CP1 ARM (comb) 48600 S5E 146000 / S6E 146100 / S3N 146200 on every
  field (report, decisions, value, trace, shield rows, Bomb / learned / m97obs / stage records) + the comb record; the
  phase observer changes nothing.
* **A2F2 == committed M121 CP1 REF (fork2) 48600 S6E 146100** on every field; comb record `fork2_only` with
  guard ≠ fork2 0; decouple record: 9,342 rule calls, 0 field disagreements.
* **Pipelines 162990–162992 (lineage 48600, both arms)**: stage / difficulty ok, learned check ok, comb / phase /
  decouple records ok, ARM2's rule requests == its fork2 fires. **ARM2 equals ARM1 up to the first rule-outcome
  divergence** (trace rows before it, the movement + guard row at it, Bomb steps before it):

  | stage | ARM1 frames / deaths / Bombs | ARM2 frames / deaths / Bombs | first field disagreement | first outcome divergence | ARM2 rule fires fork2 / comb counterfactual |
  |---|---|---|---|---|---|
  | S5E | 7,489 / 4 / 3 | 11,803 / 3 / 4 | 1,393 | 3,689 | 2 / 72 |
  | S6E | 24,265 / 3 / 6 | 29,311 / 2 / 6 (stage cleared; pipeline, no claim) | 1,431 | 1,431 | 14 / 127 |
  | S3N | 10,204 / 3 / 3 | 10,204 / 3 / 3 (identical) | 4,242 | none | 0 / 0 |

* **ARM2 replays** open-loop digest-equal 3/3 (S5E 11,803 steps, S6E 29,311 won, S3N 10,204).
* Seed block 162000–162999 free (70,256 seed integers; see Seeds).

## Preregistration (ledger T-20261128-415, before any CP1 episode; criteria = brief 2026-12-14, verbatim in substance)

Ratios = pooled mean value ARM2 / pooled mean value ARM1 (value = cap if cleared else alive frames).

* **CP1** (val, both arms, S5E 162000–162007 / S6E 162100–162107 at 30k, S3N 162200–162207 at 20k, × lineages
  48500 / 48600 / 48700; 24 eps per arm per stage; spec `m126-cp1-20261214`, per-job hard stop 1,281,000):
  PASS iff S6E ≥ 1.04 AND S5E ≥ 0.97 AND S3N ≥ 0.97 AND ARM2 S6E confirmed rule Bombs < ARM1 S6E confirmed rule Bombs
  (executed Bomb steps the M98 rule requested — M112 `bombs_by_source` 'rule' + 'both' — with a native bombs_used delta
  > 0). Unambiguous (self-continue to CP2) iff PASS AND S6E ≥ 1.08 AND S5E ≥ 1.00 AND S3N ≥ 0.98. **FALSIFIED iff
  S6E < 1.00** (final). Anything else: stop and wake the supervisor (a non-unambiguous pass also stops; a reported clear
  that is not genuine is an integrity stop).
* **CP2** (dev 42152–42167, ARM2 only, 144 eps): identity gate first (ARM1 recompute 48600 / 42152 × S5E / S6E / S3N ==
  the committed M121 CP2 comb dev files on every field; mismatch → stop). REF = committed M121 CP2 comb dev (S5E
  21,396.0 / 22 genuine clears, S6E 22,992.40 / 2, S3N 18,284.54 / 38). **SUPPORTED iff** S6E dev ratio ≥ 1.04 AND pooled
  S5E+S6E ≥ 1.02 AND S3N ≥ 0.97 AND ARM2 S5E genuine clears ≥ 20 AND every ARM2 reported clear genuine AND the
  lowest-seed ARM2 S5E / S6E / S3N clears replay open-loop digest-equal. **Secondary capability claim:** ARM2 S6E genuine
  dev clears ≥ 3/48 AND the lowest S6E clear replays digest-equal → candidate first Stage 6 Easy capability (counts only
  after audit). **FALSIFIED iff** S6E dev ratio < 1.00; else INDETERMINATE.
* **Report only:** confirmed Bombs by source; Bomb stock at boss-phase-11 entry; phase-11 life losses; stock empty at
  death; override rates; guard ≠ fork2 share; ARM2 rule disagreement counts.
* **Budget:** ≤ 6.0M, hard stop 7.2M; checks 200,464; CP1 3 × 1,281,000 worst; CP2 (ARM2 only) launched only if used +
  3 × stop + 160,090 ≤ 7.2M with stop = min(1,280,720, (7.2M − used − 160,090) // 3) AND each lineage's 2 × ARM2 CP1 ×
  1.05 ≤ stop; jobs ≤ 330 min; ≤ 2 worker runs.

## CP1 — FALSIFIED (final) — `cp1.json`, ledger T-20261128-418 (measurement) + T-20261128-419 (result)

Fan-out run **49142910926** (spec `m126-cp1-20261214` @ 916062a3): cp1-48500 AMD EPYC 7763 190 min, cp1-48600 Intel
Xeon Platinum 8573C 180 min, cp1-48700 AMD EPYC 9V45 110 min; 144/144 rc 0, manifests checked, nothing cut;
**2,556,439 decisions**. `collect --cp cp1` + `recompute` → cp1_reproduced true.

| stage | ARM1 (M121 ARM) mean | ARM2 (rule on fork2) mean | ratio | genuine clears ARM1 / ARM2 |
|---|---|---|---|---|
| S5E (30k) | 20,059.62 | 18,944.75 | **0.944** | 9 / 9 |
| S6E (30k) | 23,500.46 | 22,581.38 | **0.961** (< 1.00 → FALSIFIED) | 0 / 1 (48600) |
| S3N (20k) | 17,860.67 | 17,723.92 | 0.992 | 18 / 18 |

Pooled S5E+S6E 0.953. All reported clears genuine. S6E lower on all three lineages (48500 23,257 vs 24,323; 48600
22,635 vs 23,945; 48700 21,852 vs 22,234).

**Mechanism (report only):**
* The decoupling did what it was built to do: S6E confirmed rule Bombs 46 vs 128 (S5E 33 vs 71); ARM2's fork2 trigger
  fired on 127 S6E decisions where the comb row would have fired on 3,811 (counterfactual, ARM2 trajectories); the
  learned head took over part of the load (S6E learned Bombs 43 vs 15).
* Stock was conserved: S6E stock empty at death 22/75 vs 40/74. But it did not buy survival: boss phase 11 was reached in
  11 / 11 S6E episodes, with similar stock at entry (ARM2 {0: 3, 1: 7, 3: 1} vs ARM1 {0: 2, 1: 6, 2: 1, 3: 2}) and
  phase-11 life losses 4 vs 2. Overrides unchanged (S6E 9.5 vs 9.6 %), guard ≠ fork2 2.9 % in both.
* Reading: the comb-row rule's extra Bombs were not waste — they bought survival earlier in S6 / S5 — and the saved
  stock did not prevent the phase-11 deaths. M121's ARM (comb for move and rule) stays the better stack.

**Decisions M126: 2,756,903** (checks 200,464 + CP1 2,556,439) ≤ 6.0M.
