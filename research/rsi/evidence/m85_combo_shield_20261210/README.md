# M85 — best learned policy (M75 index-107) + M81 test-time TTI shield, Stage 3 Easy at 20k (G6 LONG, lane A)

Brief: `claude/taisei-rsi-worker-brief-20261210.md` rank 1 (supervisor Cycle 53) = brief 2026-12-09-f §M85 as amended
by brief 2026-12-09-g (Stage 3 at the 20k cap) and re-budgeted by brief 2026-12-10. Driver: `research/rsi/m85_combo_shield.py`;
tests: `research/rsi/test_m85_combo_shield.py`.

## Preregistration (written before any CP1 episode; criteria verbatim from the briefs)

**H85:** the test-time shield's survival gain adds to the scale-trained policy's.

**Arms per lineage** (the 3 M75 index-107 models `evidence/m75_scale_ppo_20261209/m75_arm_of_<p>/cp3_model_phase107.pt`,
p = 48500 / 48600 / 48700, sha256 = M75's committed SHA256SUMS: 57a8e07c… / ee5f5890… / 29329b3d…; deterministic argmax,
wall mask on, skills none, M81's episode harness `torch_ppo.evaluate` with TSKILL3 v1 installed by `m54._install`):
- **COMBO** = model + `m81_tti_shield.ShieldGuard(h* = 30)` (imported unchanged; `tti_shield.py` sha256 1ceaa6d4…
  = M81 prereg commit 93d95acd; `m81_tti_shield.py` sha256 ac5913c9… pinned in `pins.json`; every episode process
  fails closed on either pin);
- **NONE** = the same model, no guard.

**Seeds (lane A, block 108000–108999, collision scan in `checks/checks.json`):** CP1 Stage 3 Easy 108000–108015, CP1
Stage 1 Normal report 108100–108107, check seed 108500 (pipeline episode, used before this preregistration). CP2: dev
42152–42167 (COMBO only; the episode process refuses dev seeds without a succeeded CP1 measurement event). Sealed
43000–43099 refused.

**Episode values.** 20k value = alive frames, a clear counts 20,000 (clear-as-cap, QA-15). 10k-truncated value =
10,000 if the episode lasted ≥ 10,000 decisions, else alive frames (M81 CP3 rule; M86 `value10`).

| CP | Content | Pass (all) | Budget |
|---|---|---|---|
| 1 | Stage 3 Easy **20k**, fresh 108000–108015, COMBO vs NONE same seeds, 3 lineages; report Stage 1 Normal 20k 108100–108107 both arms | COMBO arm-mean **20k value** ≥ **1.08 ×** NONE; ≥ **2/3** lineages improve; **no lineage < 0.97 ×**; **Bombs 0** (every CP1 episode) | ≤ 2.0M (hard stop 2.0M) |
| 2 | Dev 42152–42167, COMBO only: Stage 3 Easy 20k + Stage 1 Normal 20k + Stage 1 Easy 20k guard | **SUPPORTED** iff COMBO dev S3 arm mean (**10k-truncated value**) ≥ **1.03 × max(M75 CP3 dev S3 arm mean, M81 CP3 dev SHIELD arm mean)** AND Normal dev clears ≥ **max of the two parents'** AND Easy dev clears ≥ **46/48**. **FALSIFIED:** CP1 FAIL or CP2 S3 < 1.00 × that max. Else INDETERMINATE | ≤ 2.9M (hard stop 2.9M) |

**Parents' references (recomputed by `parents_reference()` from the committed files; tested):**
- M75 CP3 dev S3 arm mean = (8,920.25 + 8,204.625 + 8,063.5625) / 3 = **8,396.1458…** (`m75_scale_ppo_20261209/cp3/cp3.json` final.S16); M75 Normal dev clears **41**.
- M81 CP3 dev SHIELD S3 arm mean = 38,005 / 4 = **9,501.25** (`m81_tti_shield_20261209/cp3/cp3.json` rule.s3_arm_mean); M81 Normal dev clears **48** (normal_report, 16 / 16 / 16).
- → CP2 thresholds: S3 arm mean ≥ 1.03 × 9,501.25 = **9,786.2875** (SUPPORTED), < 9,501.25 → FALSIFIED; Normal dev clears ≥ **48 / 48**; Easy ≥ 46 / 48.

**Readings fixed now (before any data):**
- Arm mean = mean of the 3 per-lineage means (16 episodes each). Lineage "improves" iff its COMBO / NONE ratio > 1.
- CP1 "Bombs 0" counts every CP1 episode (Stage 3 and the Normal report).
- CP2 Normal / Easy clears are counted over all 48 COMBO episodes (3 lineages × 16 dev seeds); M81's Normal reference is its CP3 Normal report (48/48), M75's its CP3 Normal (41/48), as the brief's "max of the two parents'" reads.
- **Unambiguous pass (self-continue to CP2):** every CP1 condition clears by > 2 % relative (arm ratio > 1.08 × 1.02 = 1.1016; every lineage ratio > 0.97 × 1.02 = 0.9894) or by ≥ 1 count for integers (improved = 3/3); Bombs 0. Otherwise stop after CP1 and wake the supervisor.
- Report (both CPs): Stage 3 clears per arm, the 10k-truncated value, reach-10k counts, deaths by class (`m7.classify_fatal`), override rate (alive decisions), action-change rate, stay share, game-over decision histogram. CP2 also reports the 42160–42167 split (h* was chosen on 42152–42159 states) and COMBO's dev Stage 3 **20k value and clears** (report only; no claim by the worker).

**Budget (supervisor re-budget, brief 2026-12-10, written reason):** the 20k Stage 3 cap was the supervisor's change in
brief -g and roughly doubles Stage 3 episode cost (M86 CP1's identical shape used 1.79M), so this is a re-plan, not an
overrun: CP1 ≤ 2.0M, CP2 ≤ 2.9M, task ≤ 4.5M expected, **hard stop 6.0M** (checks ≤ 0.1M + CP1 2.0M + CP2 2.9M = 5.0M ≤ 6.0M).
Runner reservations: each job (one lineage, both arms, same CPU) reserves 20,015 decisions per episode against a third
of the checkpoint hard stop; CP1's 32 Stage 3 criterion episodes per job (640,480 worst) are queued — and therefore
reserved — before the Normal report episodes, which are cut first; CP2's 48 criterion episodes per job (960,720 worst)
fit 966,666. 1 worker run.

**Execution:** GitHub-hosted runners via the M80 fan-out (job specs `m85-cp1-20261210`, later `m85-cp2-20261210`), one
lineage per job with both arms in the same job (same CPU, recorded in `runner_job.json`), pinned math env; collected
with manifests (`m85_combo_shield.py collect`). `recompute` recomputes every checkpoint from the committed episode files.

## CP1 result — PASS (unambiguous) → self-continue to CP2

Fan-out run **48400883176** (spec `m85-cp1-20261210`, preregistration T-20261128-267), one lineage per job with both
arms in the same job, pinned math env: 48500 AMD EPYC 7763 (33.5 min), 48600 Intel Xeon Platinum 8573C (29.9 min),
48700 AMD EPYC 9V74 (24.1 min); outputs committed back (c7f3ca88 / 4deef285 / 12ce2777), manifests checked by
`collect`; no episode cut by the budget. `cp1/cp1.json` (recomputed by `recompute`).

| lineage | NONE 20k value | COMBO 20k value | ratio | NONE / COMBO Stage 3 clears |
|---|---|---|---|---|
| 48500 | 8,065.94 | 12,218.94 | 1.515 | 0 / 5 |
| 48600 | 8,133.56 | 11,965.00 | 1.471 | 0 / 2 |
| 48700 | 7,406.75 | 11,448.50 | 1.546 | 0 / 1 |
| **arm mean** | **7,868.75** | **11,877.48** | **1.509** | **0 / 8 of 48** |

Conditions: arm ratio **1.509 ≥ 1.08** (unambiguous > 1.1016) ✔; improved **3/3** ✔; floor min **1.471 ≥ 0.97** ✔; Bombs
**0** (all 144 CP1 episodes) ✔ → **PASS, unambiguous on every condition.**

Report only: 10k-truncated value NONE 7,739.04 vs COMBO 9,364.81 (1.21×; reach-10k 8 vs 30 of 48); deaths 144 vs 136;
fatal transitions laser-proximate (laser + both) share 0.076 vs 0.257 (the shield removes bullet deaths; lasers remain);
COMBO override rate 2.61 % of alive decisions; action-change rate 0.155 → 0.174; stay share 0.755 → 0.704 (no freeze).
Game-over decision histogram (2k buckets) NONE {4k: 12, 6k: 15, 8k: 13, 10k: 7, 14k: 1}, COMBO {4k: 3, 6k: 3, 8k: 12,
10k: 12, 12k: 5, 14k: 5}. **Stage 3 Easy clears at the 20k cap: COMBO 8 / 48 (5 / 2 / 1), NONE 0 / 48** (training-side
seeds, report only). Stage 1 Normal 20k report (108100–108107): COMBO 24 / 24 clears, 4 deaths; NONE 21 / 24, 27 deaths.

**Decisions:** checks 13,808 + CP1 1,517,184 = **1,530,992** of 4.5M expected (hard stop 6.0M).

## CP2 result (final) — H85 INDETERMINATE

Fan-out run **48410572013** (spec `m85-cp2-20261210`; CP1 measurement T-20261128-272 succeeded before the spec), dev
42152–42167, COMBO only, one lineage per job: 48500 AMD EPYC 7763 (30.3 min), 48600 / 48700 Intel Xeon 6975P-C
(18.2 / 19.4 min); outputs committed back (dd24db20 / 1fd4f39a / 907620a0), manifests checked by
`collect`; no episode cut. `cp2/cp2.json` (recomputed by `recompute`).

| lineage | S3 10k-truncated mean | S3 20k value | S3 clears (20k) | reach 10k | Normal clears / deaths | Easy clears / deaths |
|---|---|---|---|---|---|---|
| 48500 | 9,582.31 | 13,777.69 | 4 / 16 | 12 | 16 / 2 | 16 / 0 |
| 48600 | 9,570.63 | 12,637.56 | 4 / 16 | 11 | 16 / 6 | 16 / 1 |
| 48700 | 9,883.19 | 13,326.19 | 4 / 16 | 13 | 16 / 1 | 16 / 1 |
| **arm** | **9,678.71** | **13,247.15** | **12 / 48** | 36 | **48 / 48**, 9 | **48 / 48**, 2 |

Criteria (preregistered): S3 arm mean **9,678.71 = 1.0187 × max(8,396.15, 9,501.25)** — needed ≥ 1.03 × 9,501.25 =
9,786.29 ✘ (and ≥ 1.00 × → not falsified); Normal dev clears **48 ≥ 48** ✔; Easy dev clears **48 ≥ 46** ✔; Bombs 0.
→ **H85 INDETERMINATE** (CP1 PASS; CP2 S3 between 1.00 × and 1.03 × the better parent).

Report only: split 42160–42167 arm mean 9,600.75 (1.0105 × 9,501.25; M81's own split 9,438.67). **Stage 3 Easy dev
clears at the 20k cap: 12 / 48 (4 / 4 / 4), 20k value arm mean 13,247.15** (no worker claim; G2 decision is the
supervisor's). 36 / 48 Stage 3 dev episodes reach 10k, so the 10k-truncated value is near its ceiling (10,000 =
1.0525 × 9,501.25): 1.03 × needed ≥ 97.9 % of the ceiling. Fatal transitions 131: bullet only 83, laser + both 37
(laser-proximate share 0.282), neither 11; game-over decision histogram {6k: 4, 8k: 8, 10k: 13, 12k: 2, 14k: 8, 16k: 1};
override rate 2.80 % of alive decisions; action-change rate 0.175; stay share 0.705.

**Decisions:** checks 13,808 + CP1 1,517,184 + CP2 1,769,497 = **3,300,489** (≤ 4.5M expected, hard stop 6.0M); 1 worker run.
