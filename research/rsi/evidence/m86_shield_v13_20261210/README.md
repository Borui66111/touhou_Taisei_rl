# M86 — M81's TTI shield with v1.3 sliding-window laser hazards, Stage 3 Easy at 20k (lane B, G6 LONG)

Brief `claude/taisei-rsi-worker-brief-20261209-g.md` task M86 (rank 2, supervisor Cycle 52). Driver
`research/rsi/m86_shield_v13.py`, tests `research/rsi/test_m86_shield_v13.py`. Lane B; base `edc9cf44`.

## Preregistration (written and committed before any CP1 / CP2 episode)

**H86:** M81's remaining Stage 3 deaths shift to bullet+laser because the shield's time-to-impact (TTI) treats lasers
as static. M79 showed v1.3 (sliding window, physical point correspondence) beats v1.1 on both misses (643 vs 771) and
false alarms (523 vs 615) on fresh states. Using v1.3 laser hazards inside the shield lengthens Stage 3 survival.

**Arms** (the three M63 E28r children `e28r_s3ppo_of_{48500,48600,48700}`, committed `model.pt` sha256-checked against
M63's SHA256SUMS; deterministic argmax, wall mask on, skills NONE; the M81 episode harness `torch_ppo.evaluate` with
TSKILL3 v1 installed by `m54._install`; h* = 30):
- **SHIELD-v1** = M81 exactly: `m81_tti_shield.ShieldGuard(h = 30)` over `research/rsi/tti_shield.py`, sha256
  `1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd` (byte-identical to M81's preregistration commit
  93d95acd; asserted in every episode process).
- **SHIELD-v13** = the same pure rule `tti_shield.shield_action(x', masked_logits, chosen, 30)`, where x' is the
  policy's own input vector with ONLY its 18 TTI entries x[552:570] replaced by the TSKILL3 v1.3 entries of the SAME
  snapshot the policy observed: `obs_tskill3.tskill3_block(env.prev, schema=SCHEMA_V13, velocity_mode='exported')[6:24]`,
  cast to float32 exactly like the v1 block. The policy keeps consuming its unchanged v1 observation.
- **Written interpretation (fixed before any data):** the v1.3 block is computed with `velocity_mode='exported'` (v1's
  bullet velocities; an explicit argument the core function already supports) so that the only difference to
  SHIELD-v1 is the laser hazard model (v1.3 sliding window with Taisei's collision radius max(hw − 4, 2)). With v1.3's
  default `fd_nomove`, PFLAG_NOMOVE bullet hazards would also change and SHIELD-v13 could not equal SHIELD-v1 on
  no-laser states, which the brief's step 0 requires. `tti_shield.py` and `obs_tskill3.py` are unchanged.

**Step 0 (fail closed; `m86_shield_v13.py checks`; results below, all PASS before this preregistration):**
(a) `tti_shield.py` sha256 pinned (above); (b) v1.3 uses only the current snapshot: it is computed inside the
environment's reset/step from `env.prev`, the snapshot whose v1 block the policy consumes, by one `tskill3_block` call
with no `prev_snapshot`, no fork, no future frame, no oracle (AST-checked by the tests); at every decision the guard
asserts that the policy's captured input x[552:570] equals the v1 block cached for that same observation (same
snapshot), else the episode fails; (c) SHIELD-v13 = SHIELD-v1 bit-for-bit on states with no collision-active laser
segment, on a pipeline episode (check seed 118500, E28r 48500, Stage 3 Easy 20k, SHIELD-v13 arm) and on a committed
fixture of 300 no-laser + 300 laser states re-checked offline by the tests; (d) M86's SHIELD-v1 harness reproduces
M81's committed CP2 episode (e28r_s3ppo_of_48500, seed 115000, 10k cap): trace rows, shield rows and final digest.

**Seeds** (lane B, block 118000–118999 scanned free before this preregistration): CP1 Stage 3 Easy 118000–118015,
CP1 Stage 1 Normal report 118100–118107, check seed 118500 (pipeline, disclosed). CP2 dev 42152–42167 only after a
`succeeded` CP1 measurement event (enforced by the episode child). Sealed 43000–43099 never. The identity check
re-ran M81's committed episode on 115000 (lane B, already used by M81).

**Checkpoints (criteria verbatim from brief -g):**

| CP | Content | Pass (all) | Cost |
|---|---|---|---|
| 1 | fresh **118000–118015**, both arms same seeds; report Stage 1 Normal 20k 118100–118107 both arms | SHIELD-v13 arm-mean 20k value ≥ 1.05 × SHIELD-v1; ≥ 2/3 lineages improve; no lineage < 0.97×; Bombs 0; override rate ≤ 8 % of alive decisions; stay share not > +0.10 vs SHIELD-v1 | ≤ 2.5M |
| 2 | dev 42152–42167, both arms, Stage 3 Easy 20k; SHIELD-v13 also Stage 1 Easy 20k guard + Normal 20k report | **SUPPORTED** iff dev S3 arm-mean 20k value SHIELD-v13 ≥ 1.05 × SHIELD-v1 AND Easy guard ≥ 47/48 clears, ≤ 24 deaths. **FALSIFIED:** CP1 FAIL or CP2 ratio < 1.00 | ≤ 3.5M |

Else INDETERMINATE. Readings fixed now: episode value at the 20k cap = alive frames, a clear counts 20,000
(clear-as-cap, QA-15); arm mean = mean over the 3 children of each child's 16-seed mean; a lineage "improves" iff its
ratio > 1; "Bombs 0" = bomb attempts + confirmed uses + bombs used summed over ALL CP1 episodes (both arms, both
stages); override rate = SHIELD-v13 overrides on alive decisions / SHIELD-v13 alive decisions, pooled over its 48
Stage 3 episodes; stay share = alive decisions with movement action 0 / alive decisions, pooled over each arm's 48
Stage 3 episodes, condition v13 − v1 ≤ 0.10 (absolute). Self-continue to CP2 only on an **unambiguous** CP1 pass (every
condition clears by > 2 % relative, or ≥ 1 count for integers: ratio > 1.05 × 1.02; improved ≥ 3; every child > 0.97 ×
1.02; override rate < 8 % × 0.98; stay delta < 0.10 × 0.98; Bombs 0); otherwise stop and wake the supervisor.
CP1 FAIL → fallback (brief): laser motion is not the shield's limiter; stop and wake the supervisor (lane B → M87).

**Report (both CPs, no criterion):** Stage 3 clears per arm (a first Stage 3 clear by a learned agent + test-time
shield would be a new capability — reported exactly, no claim), 10k-truncated mean (10,000 if the episode lasted
≥ 10,000 decisions else alive frames; comparable to M81 CP3), deaths by class (m7 `classify_fatal`; laser-proximate
share = (laser_proximate + both) / fatal transitions), override rate, action-change rate, stay share, per-decision
counts of laser states where the v1.3 TTI / shield action differs from v1.

**Execution:** GitHub-hosted runners via the M80 fan-out (push-triggered job spec; per-vendor F0′ rule): one job per
child, **both arms of a child in the same job** (same CPU), CPU model recorded per job (`runner_job.json`), pinned
math env; Stage 3 episodes are queued first, Stage 1 Normal report episodes last and **cut first** when the job budget
cannot reserve them. Outputs are committed back by the workflow and collected locally with `collect` (manifests
checked). Plan: `m86-cp1` / `m86-cp2` runner modes; `plan.py` allowlist gains the m86 entry (additive).

**Budget:** checks ≤ 60,000 decisions (charged); CP1 hard stop 2.5M (≤ 833,333 per job, reserve-then-settle 20,015
per episode); CP2 hard stop 3.5M (≤ 1,166,666 per job); M86 total ≤ 6M; ≤ 2 worker runs; by 2026-12-12 12:00 SGT;
each runner job ≤ 330 min.

### Step 0 results (checks/checks.json; all PASS; 19,574 decisions charged)
- (a) `tti_shield.py` sha256 1ceaa6d4…055ccd = M81 prereg commit 93d95acd (checked via the GitHub API at 93d95acd and
  edc9cf44).
- Seed scan: block 118000–118999 free (8,669 evidence files, 32,328 seed integers, 0 ledger seed-key hits, 0 used /
  forbidden range overlaps; lane B).
- (d) Identity: M86's SHIELD-v1 harness on e28r_s3ppo_of_48500 / 115000 / 10k = M81's committed CP2 episode —
  trace rows equal, shield rows equal, final digest equal (9,670 decisions each).
- (c) Pipeline episode (check seed 118500, e28r_s3ppo_of_48500, Stage 3 Easy 20k cap, SHIELD-v13; disclosed, not used by
  any criterion): 9,904 decisions (game over, 3 deaths: 2 bullet-only, 1 both; 246 overrides). No-laser decisions
  7,084: v1.3 TTI == v1 TTI on 7,084 / 7,084 and SHIELD-v13 action == SHIELD-v1 action on 7,084 / 7,084. Laser
  decisions 2,820: TTI differs on 1,777, shield action differs on 28. The guard's same-snapshot assertion held on all
  9,904 decisions. Fixture (300 no-laser + 300 laser states) committed; offline: no-laser 300 / 300 equal, recorded
  actions of both shields reproduced 600 / 600 (test_m86_shield_v13).
- Simulator: build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12, library sha256 b27ef36cdec43c0b…, validate_rebuilt_sim
  PASS (checks/validate_rebuilt_sim.json); torch 2.9.1+cu128 CPU; Python 3.13.

## CP1 result — FAIL → M86 FALSIFIED (preregistered: "CP1 FAIL")

Fan-out run 48345966390 (job spec `m86-cp1-20261210`, commit eb63dc45): 3 jobs, one per child, both arms in the same
job, all three on Intel Xeon 6975P-C (pinned math env), wall 32–43 min; outputs committed back
(`research/rsi/fanout/results/m86-cp1-20261210/`), manifests checked and collected with `collect --cp cp1`
(`cp1/cp1.json`, `cp1/budget.json`). 144 / 144 episodes rc 0; nothing cut by the budget.

| Stage 3 Easy 20k, 118000–118015 | SHIELD-v1 | SHIELD-v13 | ratio |
|---|---|---|---|
| e28r_s3ppo_of_48500 mean 20k value | 12,540.81 | 12,467.62 | 0.994 |
| e28r_s3ppo_of_48600 | 12,509.00 | 9,901.06 | **0.792** |
| e28r_s3ppo_of_48700 | 17,257.31 | 16,613.19 | 0.963 |
| **arm mean** | **14,102.38** | **12,993.96** | **0.921** (needed ≥ 1.05) |

Conditions: arm ratio 0.921 < 1.05 **FAIL**; lineages improved 0 / 3 (< 2) **FAIL**; no lineage < 0.97× **FAIL**
(48600 0.792, 48700 0.963); Bombs 0 (all 288 episode-arms incl. Normal) PASS; SHIELD-v13 override rate 2.95 % of
alive decisions (17,129 / 581,125) ≤ 8 % PASS; stay share v13 0.7178 vs v1 0.7107 (+0.007 ≤ +0.10) PASS.

Report only (no criterion, no claim):
- **Stage 3 clears at the 20k cap:** SHIELD-v1 **19 / 48** episodes (48500 4, 48600 4, 48700 11 of 16); SHIELD-v13
  14 / 48 (3 / 1 / 10). These are learned students (E28r children) with the M81 test-time shield on fresh training
  seeds — the first Stage 3 clears recorded for a learned policy + test-time shield in this project.
- 10k-truncated means (comparable to M81 CP3): v1 9,634.42, v13 9,552.48.
- Deaths (Stage 3): v1 117, v13 127; fatal classes v1 laser-proximate 2 / both 52 / bullet-only 50 / neither 13
  (laser share (laser + both) 0.46); v13 3 / 52 / 55 / 17 (0.43).
- Mechanism: action-change rate v1 0.230, v13 0.226; overrides on alive decisions v1 2.88 %, v13 2.95 %. On
  SHIELD-v13 decisions: no-laser 447,918 (v1.3 TTI == v1 TTI and shield action == v1 shield action on all of them,
  step 0 (c) held at scale), laser 141,748 of which TTI differs on 94,030 and the shield action differs on 3,300
  (2.3 %).
- Stage 1 Normal report (118100–118107): both arms identical (8 / 8 clears per child; deaths 0 / 3 / 3) — Stage 1
  has no collision-active lasers on these seeds, so the arms coincide, as step 0 (c) implies.

Interpretation (preregistered fallback): laser motion is not the shield's limiter. Replacing static lasers by v1.3
sliding windows changes the shield's action on only 2.3 % of laser decisions and lowers survival on every lineage.

**Decisions:** checks 19,574 + CP1 1,792,182 = **M86 1,811,756** of 6M (runs 1 of ≤ 2). No CP2 / dev episode.
Post-preregistration edit (report only, disclosed): `m86_shield_v13._pool_mech` returned an empty-dict error when
called on an empty group; fixed before collection (rule inputs unchanged; the runners ran the preregistered driver).
