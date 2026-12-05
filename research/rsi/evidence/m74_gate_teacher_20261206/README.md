# M74 (G6 LONG) — persistent-gate pickup teacher (Stage 1 Easy)

Brief: `claude/taisei-rsi-worker-brief-20261206.md`, rank 1 (supervisor Cycle 40; dispatched Cycle 40).
Driver: `research/rsi/m74_gate_teacher.py` — thin wrapper around byte-identical `m73_poc_teacher.py` 11a93e02… →
`m72_s1_pickup_ppo.py` cc93ed15… → `m70_pickup_ppo.py` 60a6a5c9… → `m67_v4_demo_ppo.py` 1929dd1b… (CONTROL path) →
`m61_stage3_ppo.py` 2cadecde…; validated `pickup_meter.py` dfb37ae8…; `risk_aware_teacher.py` 14caa1f7… unchanged.
No simulator patch, no core-module edit. Tests: `research/rsi/test_m74_gate_teacher.py`.

How the wrapper works: in every process it pins M73's sha256, then sets M73's gate threshold constant
(`GATE_MIN_ITEMS`) to 1 and replaces M73's per-action delta function (`poc_delta`, the only thing `tpoc_scores` adds)
with the brief's w-delta; task names / seeds / budgets are rebound. M73's committed code then runs unchanged: the
teacher-as-policy pieces (masked first maximum, shadow counters, meter, difficulty observer), CP2's student chains
(M72 CONTROL recipe with the teacher's aux labels for new states), the shadow labeller on validation, the queued CP3
dev orchestrator, `cp2_pass` and the final verdict (`m70.final_verdict`). `checks.json → bound_m73_equals_m74_helpers`
confirms that the rebound M73 gate / scores equal M74's own pure helpers on all 880 fixture states for both variants.

## Preregistration (ledger T-20261128-225, written before any CP1 / CP2 / CP3 episode)

**Hypothesis H74 (brief verbatim):** T_poc failed CP1 because its gate releases while the player is still below the
items. A gate that stays on while **any** of the 8 nearest items is above the player lets the teacher reach the
auto-collect line; with the same or a stronger pull to y = 140 it raises Stage 1 Easy pickups ≥ 30 % over v3-m3
without losing clears, and the anchored student inherits it (first learned P2 progress = G1 capability gain).

**Teachers (parameters fixed by the brief: 1 item, −28 px, 140.0, w ∈ {.016, .048}; no other tuning):**
- Gate **G1** = boss inactive (`obs["boss"][0]` false) **and ≥ 1** of the 8 nearest items — the same 8 items, in the
  same order, as `obs_tskill3.item_block` (pre-step snapshot `env.prev`) — has **dy < −28 px**.
- G1 false → scores = `m58.v3m3` exactly. G1 true → per action add
  **Δ = .016 × |clamp(ny) − 480| − w × |clamp(ny) − 140|** (exact `nx/ny`, clamp TOP 16 / BOTTOM 544, horizon 18 of
  `risk_aware_scores_geom`), i.e. the position term `.016 × |ny − 480|` is replaced by `w × |ny − 140|`.
  Label = first argmax (as v3-m3).
- **T_A: w = .016** (M73's pull, only the gate changed). **T_B: w = .048** (gate changed + pull ×3).
- Teacher tests (before this preregistration; `checks/checks.json → fixture_test`, re-run in CI) on **M73's 880
  committed fixture states** (`evidence/m73_poc_teacher_20261206/checks/fixture_*.jsonl.gz`, reused as the brief
  allows): G1 false on 213 states → v3-m3 scores recomputed bit-identical to the committed v3-m3 scores 213/213 and
  T_A / T_B scores bit-identical to v3-m3 213/213; G1 true on 667 states → T_A and T_B scores equal a frozen copy of
  `risk_aware_scores_geom` with the position term `w × |ny − 140|` within 1e-9 (667/667 each; max error 2.8e-14 /
  5.7e-14), labels equal the frozen copy's 667/667 each; G1(obs) = G1(TSKILL3 features) 880/880. Report: the label
  differs from v3-m3 on 448 (T_A) / 587 (T_B) of the 667 G1-true fixture states.
- **Teacher as a policy (CP1 only), M73's procedure:** deterministic, evaluation wall mask on (first maximum among
  `taisei_wall_mask_v1`-valid moves; = unmasked label unless the mask binds — counted), `torch_ppo.evaluate` planner
  path, Stage 1 Easy, 20k cap, M56 difficulty observer every step, pickup meter on, read-only shadow counters (alive
  decisions above y < 160, G1 share, teacher vs v3-m3 label disagreement; on v3-m3 episodes the shadow uses T_A's
  labels — report only).

**Seeds.** Dev 42152–42167: CP3 student final eval only (the teachers are never run on dev). Sealed 43000–43099
forbidden. M73's block 102000–102999 forbidden. CP1 teacher block **103000–103999** (rule fixed before the scan: first
1,000-block upward from 103000 with no collision; `checks.json → seed_scan`: 0 overlaps in 6,759 evidence files /
29,755 seed integers, 0 ledger seed-key hits, 0 used / forbidden range overlaps) → CP1 seeds **103000–103011** (12,
the same seeds for v3-m3, T_A and T_B). Check seed 103500: one pre-prereg T_B pipeline episode (below), not a CP1
seed and not used by any criterion. CP2 rollout seeds = M72 CONTROL's blocks 85000+ (48500) / 100000+ (48600) /
101000+ (48700) (reused as briefed, training side, exactly as M73); validation 96400–96403.

**Checkpoints (brief verbatim):**

| CP | Content | PASS iff | Cost cap |
|---|---|---|---|
| 1 | v3-m3, T_A, T_B as policies (above), Stage 1 Easy 20k, the same 12 seeds 103000–103011. **Selection rule:** among T_A / T_B with clears ≥ v3-m3 clears − 1 and deaths ≤ v3-m3 deaths + 6, select the one with the higher pooled pickups (tie → T_A); recorded in the CP1 event | a teacher is selected **and** its pooled pickups **≥ 1.30 × v3-m3** **and** its alive share above the line **> 0** | 0.6M |
| 2 | **Student** = M73's CP2 exactly (M72 CONTROL recipe: arm `ctrl`, β = 0, E28r parents, Stage 1 Easy all 6 phases incl. the phase-0 critic warm-up, rollout seeds above, torch seeds 100 p + j + 1,000,000, lr 1e-4, aux CE λ 1, FIFO 200k buffer from the rebuilt M54 aggregate, constants) with the new states' aux labels from the **selected** teacher (`m61.teacher_label(stage 1)` → M73's `poc_teacher_label` with M74 bound; step-log `v31` = teacher label, `m3` = v3-m3). CONTROL = **M72's committed phase-5 CONTROL children** (val 12,644 pickups, 12 clears, 3 deaths on 96400–96403, verified in checks). Validate the 3 ARM children on 96400–96403 with M72's val code (+ M73's read-only shadow labeller) | ARM pooled val pickups **≥ 14,541** **and** ARM val clears **≥ 11/12** **and** ARM pooled val deaths **≤ 9** | 1.3M incl. aux rebuild 450k |
| 3 | Dev eval with M73's committed queued dev orchestrator (M70/M72 `episode_job` dev episodes unchanged): ARM + M72 CONTROL children + parents, Stage 1 Easy 16 dev 20k, mask on, deterministic, difficulty checked every step, meter on. Parents must reproduce M63's clears/deaths | final criteria | 2.0M |

CP1 or CP2 FAIL → stop, commit, wake the supervisor. One `kind=measurement` event per CP; model + Adam committed at
CP2 (resumable). CP3 in run 1 only if CP1 and CP2 pass and the whole native run fits the 3.5 h cap.

**Final criteria (dev 42152–42167, Stage 1 Easy, pooled over 3 lineages) — M70/M72/M73 verbatim (`m70.final_verdict`):**
- **SUPPORTED** iff ARM ΣP ≥ 1.25 × CONTROL ΣP **and** ARM ΣP ≥ 1.25 × parents' ΣP **and** ARM > CONTROL on ≥ 2/3
  lineages **and** survival guard: ARM ΣC ≥ 46/48 and ΣD ≤ max(CONTROL ΣD + 5, 24); Bombs 0; fatal outward 0.
- **FALSIFIED** iff ARM ΣP ≤ 1.05 × CONTROL ΣP, or ARM ΣC ≤ 43/48.
- Else INDETERMINATE (incl. guard failure with the pickup gain met).
- SUPPORTED + no BLOCKING audit → verified improvement (auditor first, G5 a). No checkpoint promotion.

**Mechanism check / report-only:** as M73 — alive share above the line, pickups above / below the line (y-band) and by
type, items lost, G1-true share, label disagreement vs v3-m3, y profile incl. gate-true y quantiles
(`cp1/y_profile.json`, M73's `cp1_y_profile` over the three teachers); the non-selected teacher's CP1 numbers. CP2:
the student's agreement with its own teacher labels on G1-true states and its y profile (validation shadow).

**Budget:** M74 ≤ 3.9M decisions (incl. checks), ≤ 2 worker runs, finish by 2026-12-07 08:00 SGT; jobs ≤ 4 h,
processes < 2 h, whole native run ≤ 3.5 h. Checks used **5,702** decisions (the pipeline episode; the fixtures are
M73's committed ones).

**Fallback (brief):** CP1 FAIL with both teachers' alive share above the line < 3 % → v3-m3's risk term keeps the
planner out of the upper screen; the planner-target route to P2 is retired. CP1 FAIL on the guards → the upper screen
is unsafe for a non-oracle teacher. CP2 FAIL with CP1 PASS → the anchor transfers survival but not item seeking at
this budget (report label agreement on G1-true states).

**Environment (checks):** library ddf0540b… (`build_rebuilt_sim.sh` + shared SDL3 3.4.12; `validate_rebuilt_sim`
PASS), torch 2.9.1+cu128 CPU, Python 3.13.

**Disclosed pre-prereg check:** one T_B pipeline episode on check seed 103500 verified the CP1 child end to end:
5,702 frames, **not cleared, 3 deaths (game over)**, 840 pickups, 1,003 of 5,503 alive decisions above the line,
G1 true on 2,643. It is a single training-side episode, not a CP1 seed and not used by any criterion; nothing was
changed after it (the teachers, the seeds and the selection rule are the brief's).
