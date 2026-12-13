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
