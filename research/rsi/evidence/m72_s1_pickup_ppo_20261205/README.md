# M72 (G6 LONG) — Stage 1 pickups without the Stage 3 drop confound (ARM vs trained CONTROL)

Brief: `claude/taisei-rsi-worker-brief-20261205-b.md` rank 1 (supervisor Cycle 37). Governance G6 long-range task.
Driver: `research/rsi/m72_s1_pickup_ppo.py`, a thin wrapper around the byte-identical `m70_pickup_ppo.py`
(sha256 `60a6a5c9…6f79`), and through it the byte-identical `m67_v4_demo_ppo.py` (`1929dd1b…40f8`, CONTROL path
only) and `m61_stage3_ppo.py` (`2cadecde…36f9`, the M61 / M63 anchored-PPO driver), plus the validated
`pickup_meter.py` (`dfb37ae8…5b07`, M70 CP1). Tests: `research/rsi/test_m72_s1_pickup_ppo.py` (CI registered in both
test steps). No simulator patch; no core-module change.

## Preregistration (ledger T-20261128-219; written before any training phase and any validation / dev episode)

**H72 (brief):** M70 failed because the bonus was paid mostly for auto-attracted Stage 3 enemy drops
(~0.5–0.9 items/decision), which dominated the reward and wrecked Stage 3 survival, while Stage 1 got only 3 short
phases (2–3 episodes each) and its training pickups did not move. With Stage 1 Easy as the only training stage, the
same bonus raises confirmed Stage 1 Easy pickups by ≥ 25% over a trained CONTROL without losing clears.

### Design (both arms; M63 recipe = `m61.cmd_phase` unchanged; changes are module constants only)
- **Parents:** the three E28r children `evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt`
  (sha256 = M63 SHA256SUMS, checked in every process).
- **Recipe (M63 / M70, unchanged):** TSKILL3 v1, reward v2.1, γ 0.999, GAE 0.95, entropy 0.01, **lr 1e-4** (as
  committed), rollout 512, max_grad_norm as committed, fresh Adam in process 0 and restored across later processes,
  critic-only warm-up 25,088 decisions sharing process 0, 25,088 PPO decisions per phase, phase indices **0–5**
  (175,616 decisions per chain, as M70), wall mask on, skills NONE, one native init per process, anchor =
  aux CE λ 1 (batch 64) toward the teacher label of each state, torch seeds **100 p + j + 1,000,000** (M63's formula,
  = M70), paired across arms.
- **Only stage change:** `m61.STAGE_OF_PHASE = [1] × 12` → **Stage 1 Easy (difficulty 1, training cap 20k) in all 6
  phases, including the phase-0 critic warm-up** (in M63 / M70 the warm-up ran on phase 0's stage, Stage 3). The
  difficulty and stage are checked at every reset and pre-step state (M67's check, fail closed).
- **Aux / anchor source (exactly what is used):** every new rollout state is labelled by `m61.teacher_label(·, stage 1)`
  = **v3-m3** (`m58.v3m3`, the recipe's Stage 1 source) and appended to the recipe's FIFO 200k aux buffer, which —
  as in M63 / M70 — starts from the lineage's M54 aggregate rebuilt by deterministic replay (`m61.cmd_rebuild`,
  6 × 25,000 states: iterations 0/2/4 Stage 3 with v3.1 labels, 1/3/5 Stage 1 with v3-m3 labels). Per
  `m61.buffer_plan`, at the start of phase 0…5 the buffer holds Stage 3 (M54) states 75,000 / 74,824 / 50,000 /
  49,648 / 25,000 / 24,472, Stage 1 (M54) states 75,000 / 75,000 / 74,736 / 50,000 / 49,560 / 25,000 and this
  chain's own Stage 1 states 0 / 50,176 / 75,264 / 100,352 / 125,440 / 150,528 (FIFO continues during each phase).
  The anchor's M54 part is the recipe's and is not altered.
- **CONTROL (`ctrl`)** = the recipe exactly (pickup meter telemetry only). **ARM (`pick`)** = the recipe + **β = 30**
  unscaled reward units per item counted collected by `pickup_meter.py` (any type, attracted or not), **scaled exactly
  as M70's `bonus_scaled`** (× `reward_scale` 0.01 → **+0.30 per item**), from M70's `make_pickup_env` unchanged.
- **Same rollout seeds per lineage in both arms** (same block, same episode order): see Seeds.
- **Mechanism telemetry (report only, new read-only layer around M70's PickupEnv; returned tuple untouched):** per
  phase, ARM vs CONTROL training pickups, items lost, bonus share of the summed returned reward, alive decisions
  above the auto-collect line (y < 160) and pickups above / below it → `m72_<arm>_of_<p>/mech/phase<j>.json`.

### Seeds (scan in `checks/checks.json` → `seed_scan`; rule fixed before the scan)
- **Rollout blocks: 85000–85999 (48500), 100000–100999 (48600), 101000–101999 (48700)**, both arms. Rule: the brief's
  suggested 85000+ / 86000+ / 87000+ first; each colliding block replaced by the next free 1,000-block upward from
  88000. 86000–86999 / 87000–87999 overlap M64's used 86100–88199 (186 / 193 seed integers in committed evidence,
  ledger T-20261128-197); 88000–99999 are all used or collide (M64, M70, M67 / M68 / M69 blocks, 95000/95001/95100,
  96000–96699, M67's rejected 98000–99999 with 9 / 1 seed integers in m37 evidence). 85000, 100000 and 101000:
  **0 overlaps** in 6,345 evidence JSON files (seed-named keys), the ledger, every used block and every forbidden range.
- **Validation (brief): Stage 1 Easy 96400–96403** (20k cap) = M70's Stage 1 val seeds, reused as training-side
  validation seeds (never trained on).
- Dev 42152–42167 at CP2 only; sealed 43000–43099 never.

### G6 checkpoints (thresholds brief verbatim)
| CP | Run | Content | Pass threshold | Budget |
|---|---|---|---|---|
| 1 | 1 | ARM and CONTROL × 3 lineages, phases 0–5 (above), then validation of the 6 phase-5 children on 96400–96403 (S1 Easy 20k, deterministic argmax, mask on, difficulty checked every step, meter on); commit model + Adam (resumable) + `cp1/cp1.json` | ARM pooled S1 val pickups **≥ 1.15 × CONTROL**, **and** ARM S1 val clears **≥ CONTROL − 1** (of 12), **and** ARM pooled S1 val deaths **≤ CONTROL + 6** | ≤ 2.2M (incl. the aux rebuild 450,000 and the smoke) |
| 2 | 1 or 2 | Dev eval with M70's committed CP3 code (`val-episode --kind dev`, `dev_summary`, `cp3_compute`, `final_verdict`, `m63_parent_match`): ARM + CONTROL (phase-5 children) + parents, Stage 1 Easy, 16 dev seeds 42152–42167, 20k, mask on, deterministic, difficulty checked every step, meter on. Parents' games must reproduce M63's clears / deaths (per seed: cleared, deaths, frames) | final criteria | ≤ 2.0M |

CP1 FAIL → stop, commit, wake the supervisor. One `kind=measurement` event per CP. CP2 runs in run 1 only if CP1
passes and the whole native run fits 3.5 h (started 2026-12-05 06:51 SGT; else worker run 2, resuming from the
committed phase-5 models; finished episodes are skipped on resume). CP2 orchestration is a new job queue with at most
`nproc` budget reservations outstanding (M70's CP3 orchestrator started all 144 episode threads at once, each
reserving the 20,015-decision worst case, which would hit the 2.0M hard stop before running); the episode child,
summaries and verdict are M70's committed code.
**Total ≤ 4.2M decisions** (checks + rebuild included), **≤ 2 worker runs**, finish by **2026-12-07 08:00 SGT**;
jobs ≤ 4 h, processes < 2 h, whole native run ≤ 3.5 h.

### Final criteria (brief = M70's verbatim; dev 42152–42167, Stage 1 Easy, pooled over 3 lineages; P = confirmed pickups)
- **SUPPORTED** iff ARM ΣP ≥ 1.25 × CONTROL ΣP **and** ARM ΣP ≥ 1.25 × parents' ΣP **and** ARM > CONTROL on ≥ 2/3
  lineages **and** survival guard: ARM ΣC ≥ 46/48 and ΣD ≤ max(CONTROL ΣD + 5, 24); Bombs 0; fatal outward 0.
- **FALSIFIED** iff ARM ΣP ≤ 1.05 × CONTROL ΣP, or ARM ΣC ≤ 43/48.
- Else **INDETERMINATE** (incl. guard failure with the pickup gain met). Any incomplete candidate → INDETERMINATE;
  a G6 stop → INDETERMINATE (or FALSIFIED if the final criteria can no longer be met).
- SUPPORTED + no BLOCKING audit → verified improvement (auditor first, G5 a). No checkpoint promotion.
- Implemented by `m70_pickup_ppo.final_verdict` (committed, tested), called unchanged.

**Report only:** pickups by type; y-band histogram; CONTROL vs parents (does S1-only training alone change deaths?);
the mechanism telemetry above. The optional Stage 3 Easy val on 96500–96503 is not run.
**Fallback (brief):** CP1 FAIL with ARM training pickups not above CONTROL → a scalar bonus cannot teach item seeking at
this budget; P2 needs item-aware features or a pickup-aware teacher (re-plan). CP1 FAIL on the survival guards only →
INDETERMINATE; the supervisor decides on a smaller β.
