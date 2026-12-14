# M73 (G6 LONG) — pickup-aware anchor teacher T_poc (Stage 1 Easy)

Brief: `claude/taisei-rsi-worker-brief-20261205-c.md`, rank 1 (supervisor Cycle 38; dispatched Cycle 39).
Driver: `research/rsi/m73_poc_teacher.py` (thin wrapper around byte-identical `m72_s1_pickup_ppo.py` cc93ed15… →
`m70_pickup_ppo.py` 60a6a5c9… → `m67_v4_demo_ppo.py` 1929dd1b… (CONTROL path) → `m61_stage3_ppo.py` 2cadecde…;
validated `pickup_meter.py` dfb37ae8…; `risk_aware_teacher.py` 14caa1f7… unchanged). No simulator patch, no
core-module edit. Tests: `research/rsi/test_m73_poc_teacher.py`.

## Preregistration (ledger T-20261128-222, written before any CP1 / CP2 / CP3 episode)

**Hypothesis H73 (brief verbatim):** the student never collects above the auto-collect line because its anchor
teacher (v3-m3) targets y = 480. A teacher T_poc that targets the line only when items are above the player, trained
into the student through the same anchor, raises confirmed Stage 1 Easy pickups by ≥ 25% without losing clears.

**Teacher T_poc (parameters fixed by the brief: 4 items, −28 px, 140.0; no tuning on any seed):**
- Gate G = boss inactive (`obs["boss"][0]` false) **and** ≥ 4 of the 8 nearest items — the same 8 items, in the same
  order, as `obs_tskill3.item_block` (rows sorted by the same tuple from the pre-step snapshot `env.prev`) — have
  **dy < −28 px**.
- G false → scores = `m58.v3m3` scores exactly. G true → v3-m3 scores + `.016 × (|clamp(ny) − 480| − |clamp(ny) − 140|)`
  per action with the exact `nx/ny`, clamp (TOP 16 / BOTTOM 544) and horizon 18 of `risk_aware_scores_geom`.
  Label = first argmax (as v3-m3).
- Teacher tests (before this preregistration; `checks/checks.json → fixture_test`, re-run in CI): 880 committed
  states from two check-seed episodes (102500 v3-m3 driving, 102501 T_poc driving; 3,000 decisions each; 440 G-true +
  440 G-false kept evenly spaced): G false → scores bit-identical to `m58.v3m3` (recomputed from the committed obs +
  raw bullet geometry) 440/440; G true → equal to a frozen copy of `risk_aware_scores_geom` with `target_y = 140`
  within 1e-9 440/440 (max error 2.8e-14), label reproduced 440/440; G from the obs/snapshot = G from the TSKILL3
  feature row (boss flag + item dy features) 880/880. T_poc label ≠ v3-m3 label on 262/440 G-true fixture states.
- **Teacher as a policy (CP1 only):** deterministic, evaluation wall mask on (the teacher's scores restricted to the
  `taisei_wall_mask_v1` valid moves, first maximum; = unmasked label unless the mask binds — counted), torch_ppo.evaluate
  planner path, Stage 1 Easy, 20k cap, M56 difficulty observer every step, pickup meter on, read-only shadow counters
  (alive decisions above y < 160, G share, T_poc vs v3-m3 label disagreement).

**Seeds.** Dev 42152–42167: CP3 student final eval only (T_poc teacher is never run on dev). Sealed 43000–43099
forbidden. CP1 teacher block **102000–102999** (rule fixed before the scan: first 1,000-block upward from 102000 with
no collision; 0 overlaps in 6,653 evidence files / 29,652 seed integers, ledger seed keys, used / forbidden ranges,
M72's blocks) → CP1 seeds **102000–102011** (12, same seeds for both teachers); check seeds 102500 / 102501 (fixture +
one pre-prereg T_poc pipeline episode on 102500, not used by any criterion). CP2 rollout seeds = M72 CONTROL's blocks
85000+ (48500) / 100000+ (48600) / 101000+ (48700) (reused as briefed, training side); validation 96400–96403.

**Checkpoints (brief verbatim):**

| CP | Content | PASS iff | Cost cap |
|---|---|---|---|
| 1 | T_poc vs v3-m3 as policies (above), Stage 1 Easy 20k, seeds 102000–102011 | T_poc pooled pickups ≥ 1.30 × v3-m3 **and** T_poc clears ≥ v3-m3 clears − 1 (of 12) **and** T_poc deaths ≤ v3-m3 deaths + 6 **and** T_poc alive share above the line > 0 | 0.5M |
| 2 | ARM = M72's CONTROL recipe exactly (arm `ctrl`, β = 0, E28r parents, Stage 1 Easy all 6 phases incl. the phase-0 critic warm-up, rollout blocks above, torch seeds 100 p + j + 1,000,000, lr 1e-4, aux CE λ 1, FIFO 200k buffer from the rebuilt M54 aggregate, constants) with **one change**: in the training-phase processes `m61.teacher_label(stage 1)` returns the T_poc label for new states (step-log `v31` = T_poc label, `m3` = v3-m3 label; the M54 aggregate rebuild keeps its v3.1 / v3-m3 labels). CONTROL = **M72's committed phase-5 CONTROL children** (not retrained; val 12,644 pickups, 12 clears, 3 deaths on 96400–96403, verified in checks). Validate the 3 ARM children on 96400–96403 with M72's val code (+ read-only shadow labeller) | ARM pooled val pickups **≥ 14,541** (1.15 × 12,644) **and** ARM val clears **≥ 11/12** **and** ARM pooled val deaths **≤ 9** | 1.3M incl. aux rebuild 450k |
| 3 | Dev eval, queued orchestrator (≤ nproc reservations outstanding; M70/M72 `episode_job` dev episodes unchanged): ARM + M72 CONTROL children + parents, Stage 1 Easy 16 dev 20k, mask on, deterministic, difficulty checked every step, meter on. Parents must reproduce M63's clears/deaths/frames | final criteria | 2.0M |

CP1 or CP2 FAIL → stop, commit, wake the supervisor. One `kind=measurement` event per CP; model + Adam committed at
CP2 (resumable). CP3 in run 1 only if CP1 and CP2 pass and the whole native run fits the 3.5 h cap.

**Final criteria (dev 42152–42167, Stage 1 Easy, pooled over 3 lineages) — M70/M72 verbatim (`m70.final_verdict`):**
- **SUPPORTED** iff ARM ΣP ≥ 1.25 × CONTROL ΣP **and** ARM ΣP ≥ 1.25 × parents' ΣP **and** ARM > CONTROL on ≥ 2/3
  lineages **and** survival guard: ARM ΣC ≥ 46/48 and ΣD ≤ max(CONTROL ΣD + 5, 24); Bombs 0; fatal outward 0.
- **FALSIFIED** iff ARM ΣP ≤ 1.05 × CONTROL ΣP, or ARM ΣC ≤ 43/48.
- Else INDETERMINATE (incl. guard failure with the pickup gain met).
- SUPPORTED + no BLOCKING audit → verified improvement (auditor first, G5 a). No checkpoint promotion.

**Report-only:** pickups by type and y-band; per episode/phase share of alive decisions above the line, pickups
above/below, items lost, G share, T_poc vs v3-m3 disagreement; for the student, agreement with its own T_poc labels on
G-true states (CP2 val shadow; training step logs).

**Budget:** M73 ≤ 3.8M decisions (incl. checks), ≤ 2 worker runs, finish by 2026-12-07 08:00 SGT; jobs ≤ 4 h,
processes < 2 h, whole native run ≤ 3.5 h. Checks used 17,825 decisions (fixtures 6,000 + pipeline episode 11,825).

**Fallback (brief):** CP1 FAIL on pickups → going above the line is not where the lost items are, or the target is too
weak; P2 re-plan from the meter's lost-item positions. CP1 FAIL on deaths → the line is unsafe on Stage 1 Easy for a
non-oracle teacher. CP2 FAIL with CP1 PASS → the anchor transfers the teacher's survival but not its item seeking at
this budget (report label agreement on G-true states).

**Environment (checks):** library 8cfb95ca… (`build_rebuilt_sim.sh` + shared SDL3 3.4.12; `validate_rebuilt_sim` PASS),
torch 2.9.1+cu128 CPU, Python 3.13.

**Disclosed pre-prereg check:** one T_poc pipeline episode on check seed 102500 (11,825 frames, cleared, 0 deaths,
981 pickups, 796 alive decisions above the line) verified the CP1 child end to end. It is not a CP1 seed and is not
used by any criterion; the CP1 criteria are the brief's, unchanged.

## CP1 result (ledger T-20261128-223) — **FAIL on the pickup condition → M73 stopped per the preregistration**

Run 2026-12-06 00:20–00:26 SGT (2 cores, 24 episodes, every process ≤ 32 s), driver = preregistered code path
(the only post-prereg edit is the report-only `cp1_y_profile`, which reads committed files). `cp1/cp1.json`;
`m73_poc_teacher.py recompute` → cp1_reproduced true, fixture_check pass, 0 manifest mismatches.

| Seeds 102000–102011, Stage 1 Easy 20k | v3-m3 | T_poc | Threshold | |
|---|---|---|---|---|
| Pooled confirmed pickups | 11,255 | 12,744 (**1.132×**) | ≥ 1.30× | **FAIL** |
| Clears (of 12) | 12 | 12 | ≥ 11 | pass |
| Deaths | 6 | 5 | ≤ 12 | pass |
| Alive share above the line (y < 160) | 0 | 1.04 % (1,515 / 146,285) | > 0 | pass |

Report only: items lost 4,389 → 3,672 (−16 %); pickups above the line 0 → 258; point 10,046 → 11,416, power
1,205 → 1,322; T_poc per-seed pickups 985–1,173 (v3-m3 891–1,049); mean alive frames 12,635 → 12,190 (all clears);
Bombs 0; impossible pickups 0; mask never bound (0 interventions); difficulty [1] every step. G true on 36.7 % (v3-m3
driving) / 32.7 % (T_poc driving) of alive decisions; T_poc vs v3-m3 label disagreement 21.7 % / 18.7 % of alive
decisions.

Mechanism (report only, `cp1/y_profile.json`): T_poc's median alive y stays at 480.5 (v3-m3 485.0); 5 % quantile 259
(v3-m3 477); 6.6 % of alive decisions above y 300, 1.0 % above the line. On G-true states the median y is 450 — the
gate mostly fires while the player is still low and switches off as the player rises past the items (once most of
the 8 nearest items are no longer > 28 px above, the target returns to 480), so T_poc rarely reaches the line.
Inferred, not tested: the brief's gate (dy relative to the player) is self-cancelling; an absolute-position gate or
hysteresis would be needed to hold the player above the line.

Per the preregistration and the brief's fallback: CP1 FAIL on pickups → stop (no CP2 / CP3; no aux rebuild was
spent). Decisions: checks 17,825 + CP1 298,684 = **316,509** of the 3.8M M73 budget; 1 of ≤ 2 worker runs.
