# M130: shield-gated POC pickup layer on the M81 Stage 1 Easy shield stack (lane A)

Brief `claude/taisei-rsi-worker-brief-20261214-c.md`, lane A section (supervisor Cycle 92). This is a LONG task (≤ 2 runs) and
this is run 1. No training, so no training or labelled dataset (no DATASET_CARD).

**H130:** an observation-only layer moves the player toward the auto-collect line (POC, y < 160) whenever items are above
it. It sits between the policy and the unchanged M81 shield. The hypothesis is that it raises confirmed Stage 1 Easy pickups
and the collected share without losing clears.

## Code
* `research/rsi/poc_layer.py` (sha256 b6c5e600…): pure and observation-only. It imports only `math`, and an AST test checks
  this. Its inputs are the policy's TSKILL3 v1 feature row (x[1]·560 = player y, x[8] = boss flag, x[570:610] = the 8
  nearest items) and the policy's masked logits and chosen action.
  * The gate is injected: the driver passes the pinned `m74_gate_teacher.gate1_from_features` (ab7034c3…). A test checks
    that binding.
  * Gate true: the proposal keeps the policy's horizontal direction and focus flag. Vertical is UP if y > 140.0
    (`m73.POC_TARGET_Y`), otherwise none. A masked proposal keeps the policy action.
  * Gate false: the policy action passes unchanged.
* `research/rsi/m130_poc_layer.py` (sha256 1db53a91…): the driver. Episodes are `torch_ppo.evaluate` exactly as
  `m81_tti_shield.cmd_episode`: E28r children (sha-gated on M63's SHA256SUMS), TSKILL3 v1 via `m54._install`,
  deterministic argmax, wall mask on, skills NONE, reward preset v2.1 (report only), Stage 1 Easy, 20k cap.
  * **REF** = `m81_tti_shield.ShieldGuard(Capture, h* = 30)`, unchanged.
  * **ARM** = `PocShieldGuard`. It repeats ShieldGuard's computation:
    * the same mask call;
    * the same fail-closed check that the policy argmax equals evaluate's action;
    * `poc_layer.propose`;
    * the unchanged `tti_shield.shield_action(x, masked logits, proposal, 30)`. This is the call ShieldGuard makes with
      the policy action.

    `ShieldGuard.__call__` cannot itself take a proposal: its argmax assertion would fail closed on every changed
    decision. The composition is therefore re-stated, and step 0 checks it: with the layer off, it equals REF on every
    field.
  * Both arms also run three read-only observers:
    * the pinned `pickup_meter.EpisodeMeter` (dfb37ae8…);
    * M97's native-state observer (`m97_s3_clear_confirm.make_obs_class`, dfb0df97…), used for genuine-clear flags;
    * a position recorder: per decision, the pre-step player y, alive flag, stored power, difficulty and stage.
* Pins, checked in every process: m81_tti_shield ac5913c9…, m74_gate_teacher ab7034c3…, m73_poc_teacher 11a93e02…,
  pickup_meter dfb37ae8…, tti_shield 1ceaa6d4…, m97_s3_clear_confirm dfb0df97…. No pinned file is edited.
* `test_m130_poc_layer.py`: 19 tests. They cover the AST, directions, proposals, mask, gate binding, rules, seed gate and
  mechanism. One test checks that PocShieldGuard with the layer off == ShieldGuard on 50 random inputs, and that it
  fails closed on a wrong action. The CI and plan.py allowlist changes are additive.

## Step 0 checks: PASS (84,329 decisions, ≤ 0.3M)
Run locally on 2 cores under the pinned math env. Library c76e7d99… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12;
validate_rebuilt_sim PASS). torch 2.9.1 CPU. Details are in `checks/checks.json`.

* **Pins and models:** all 3 model shas are OK, and all 144 M81 CP3 S1 Easy dev files (48 episodes × json / trace / shield rows) match M81's SHA256SUMS. M81 h* = 30.
* **Seed block 155000–155999 is free** (71,548 seed integers scanned). Two exact 6-digit ledger text hits are excused and
  disclosed. Both are `155282` inside the 64-hex `tti_fork_comb_sha256` of T-20261128-403 and T-20261128-406, so neither is
  a seed.
* **REF identity:** e28r_s3ppo_of_48600 on dev 42152 / 42153 / 42154 reproduces the committed M81 CP3 files on every
  field: report, decisions, overrides, fatal, model sha, trace rows and shield rows.
* **ARM with the layer off == REF:** checked on 48600 / 42152, on every field.
* **ARM pipelines:** seeds 155990 / 155991 / 155992 on lineages 48500 / 48600 / 48700. In each:
  * the gate is true and the layer changes the action (2,671 / 4,568 / 1,291 gate-true decisions);
  * 0 final actions are masked, and there is one shield row per decision;
  * the power consistency is 1.0 on 191 / 288 / 56 eligible decisions, with 0 impossible pickups;
  * the open-loop replays (M97 replay child) are digest-equal 3/3.
* **Report only, no criterion:** the pipeline ARM episodes collected nearly every item (2,299 pickups, 105 lost).
  However, 2 of the 3 ended in game over. Results were 1/3 clears and 8 deaths, 7 of them above the POC line.

## Preregistration
The criteria are copied verbatim from the brief into the ledger `experiment_plan` "M130 preregistration".
* Share = pickups / (pickups + items lost), pooled.
* Clears = reported clears.
* A non-genuine reported clear in either arm blocks self-continuation.

* **CP1** (val, both arms, S1 Easy 20k, 155000–155015 × 3 lineages = 48 episodes per arm).
  * **PASS:** ARM pickups ≥ 1.10 × REF AND ARM share ≥ REF share + 0.08 AND ARM clears ≥ REF clears − 1 AND ARM
    deaths ≤ REF deaths + 4 AND Bombs 0.
  * **Unambiguous** (self-continue to CP2): pickups ≥ 1.15 × AND share ≥ + 0.12 AND clears ≥ REF AND deaths ≤ REF + 2.
  * **FALSIFIED:** ARM pickups < 1.05 × REF OR ARM clears ≤ REF clears − 4 (final).
  * Anything else: stop and wake the supervisor.
* **CP2** (dev 42152–42167 × 3 lineages, both arms, S1 Easy 20k). REF must reproduce the committed M81 CP3 Easy dev
  clears / deaths per episode; otherwise it fails closed.
  * **SUPPORTED iff** all of the following hold:
    * ARM pickups ≥ 1.10 × REF, pooled;
    * ARM > REF pickups on 3/3 lineages;
    * ARM share ≥ REF share + 0.08;
    * ARM clears ≥ 47/48;
    * ARM deaths ≤ REF deaths + 4;
    * Bombs 0;
    * every ARM reported clear is genuine;
    * the lowest-seed ARM clear replays digest-equal.
  * **FALSIFIED iff** ARM pickups < 1.05 × REF OR ARM clears ≤ 44/48.
  * Otherwise INDETERMINATE.
* **Budget:** ≤ 4.0M decisions, hard stop 4.8M. Each fan-out job covers one lineage with both arms: 32 episodes, worst
  case 640,480, per-job hard stop 641,000. Jobs are ≤ 330 min.

## CP1 (val, both arms): FALSIFIED (final)
Spec @ c68c00ff → fan-out run **49174025007**:

| job | CPU | wall |
|---|---|---|
| cp1-48500 | Intel Xeon 6973P-C | 324 s |
| cp1-48600 | Intel Xeon 6975P-C | 299 s |
| cp1-48700 | AMD EPYC 9V45 | 262 s |

All 96/96 episodes returned rc 0, manifests were checked, and nothing was cut. The checkpoint used **763,024 decisions**.
`collect --cp cp1` and `recompute --cp cp1` give the same result (`cp1.json`).

| pooled (48 eps / arm) | REF (M81 shield) | ARM (+ POC layer) |
|---|---|---|
| confirmed pickups | 50,978 | **26,425 (0.518×)** |
| items lost | 16,953 | 1,257 |
| share | 0.750 | **0.955 (+0.204)** |
| clears (all genuine) | **48** | **1** |
| deaths | 3 | 143 |
| Bombs | 0 | 0 |
| alive decisions | 579,488 | 173,828 |

**Rule:** ARM pickups < 1.05 × REF (0.518) AND ARM clears ≤ REF − 4 (1 vs 48) → **FALSIFIED**. Both falsifiers hold.
The share criterion passed (+0.204).

Per lineage, pickups / lost / clears / deaths:

| lineage | REF | ARM |
|---|---|---|
| 48500 | 16,800 / 5,595 / 16 / 1 | 7,133 / 326 / 0 / 48 |
| 48600 | 16,817 / 5,722 / 16 / 1 | 10,535 / 609 / 1 / 47 |
| 48700 | 17,361 / 5,636 / 16 / 1 | 8,757 / 322 / 0 / 48 |

### Mechanism (report only)
* **The layer does what it says, but survival does not hold.**
  * Pickups per alive decision: ARM 0.152 vs REF 0.088 (1.73×).
  * Almost nothing is lost (1,257 vs 16,953).
  * Pickups above POC: 14,239 for ARM; REF never went above the line.
  * The ARM was alive above POC on 32.4 % of alive decisions; REF on 0 %.
* **Deaths happen in the upper screen.**
  * 115 of the 143 ARM deaths are above POC (REF: 0 of 3).
  * Killer class (m7.classify_fatal): bullet only 105, and 38 "neither" (enemy body or unmeasured).
* **The shield fires but cannot save the climb.**
  * Override rate: ARM 6.68 % vs REF 0.55 %.
  * 11,705 of the 12,248 ARM overrides fall on decisions the layer changed.
* **Gate and layer activity:**
  * The gate is true on 97,104 alive decisions; the layer changed 97,102 of them. No proposal was masked.
  * Final stored power, mean: ARM 216.4 vs REF 447.0. The ARM runs end early.
* **Brief fallback:** this is FALSIFIED on clears. With the v1 shield, the upper screen of Stage 1 Easy is unsafe. A
  comb-fork variant is the supervisor's call. The pickup ceiling argument still stands: the ARM loses only 4.5 % of items.

Decisions M130: **847,353** (step 0 84,329 + CP1 763,024), within the 4.0M budget. M131 does not apply: it needs M130
SUPPORTED.
