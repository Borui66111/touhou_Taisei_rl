# M88 — Stage 3 long-horizon training (G6 LONG, lane A): STEP 0 — premise literally true, arm ≈ control → blocked for re-plan

Brief: `claude/taisei-rsi-worker-brief-20261210.md` rank 3 (supervisor Cycle 53). Driver: `research/rsi/m88_long_horizon.py`
(`step0` reads committed files only; the CP1 runner / validation / checks code is written but **unused**); tests:
`research/rsi/test_m88_long_horizon.py`. **No preregistration, no criteria used, no training or validation seed played.**

## Step 0 (fail closed, before any preregistration) — `checks/step0.json` (`m88_long_horizon.py step0`)

**Training rollout cap (code):** every M75 phase runs `m75.cmd_phase_child → m67.cmd_phase_child → m61.main → m61.cmd_phase`,
which trains with `torch_ppo.train(_cfg(a, stage, TRAIN_CAP[stage]), …)` and `_cfg` sets `EnvConfig(max_frames=cap)`;
`m61.TRAIN_CAP = {3: 10_000, 1: 20_000}` (m61_stage3_ppo.py:108, :285-288, :554). M68 / M75 do not override it (they check
`cap == m61.TRAIN_CAP[stage]`). → **Stage 3 training rollouts end at 10,000 decisions.**

**Training rollout cap (data):** M75's committed steps logs, 102 phases per lineage (indices 6–107; 1,279,488 Stage 3
decisions per lineage): max Stage 3 episode step k = **9,999** in all three lineages; **0** Stage 3 decisions with
k ≥ 10,000. (Stage 1 Normal episodes run to k = 13,160–13,280: a Normal clear takes ≈ 13k decisions.)

**v3.1 aux labels past 10k:** `m54.v31_label(env, obs)` = `risk_aware_scores_geom` over the current snapshot's raw enemy
bullets (`m49.raw_enemy_bullets_v31` / `m36.raw_enemy_bullets`) — no frame / time input, so the label rule is defined
past 10k exactly as before; but no Stage 3 state with k ≥ 10,000 has ever entered the aux buffer.

→ The brief's fail-closed condition ("training already runs Stage 3 past 10k") is **not** met: the premise is true.

## Why M88 was not preregistered anyway: the ARM as briefed changes ~2 % of Stage 3 training episodes

How each Stage 3 training episode segment ended (same committed logs, `segment_ends`):

| lineage | Stage 3 phases | segments | game over | cut by the phase boundary (25,088 decisions) | **reached the 10k cap** | median final k | cap segments in the last 12 Stage 3 phases (84–106) |
|---|---|---|---|---|---|---|---|
| 48500 | 51 | 192 | 133 | 51 | **8** | 7,546 | 2 |
| 48600 | 51 | 200 | 147 | 51 | **2** | 6,196 | 1 |
| 48700 | 51 | 199 | 147 | 51 | **1** | 6,558 | 0 |

Only **11 of 591** Stage 3 training segments (1.86 %) reached the 10k cap: under the sampled (stochastic) training
policy, episodes end by game over (median final step 6.2–7.5k) or are cut by the phase boundary long before 10k. The
ARM's only change (Stage 3 cap 20k instead of 10k) acts on exactly those cap segments — **≈ 0.86 continued episodes per
lineage over M88's 12 Stage 3 phases (3 in the last 12 phases, summed over the 3 lineages)** — and a continued episode
can reach k = 20k only if it started within the first ~5k decisions of its phase. So ARM ≈ CONTROL: after the first
continued episode the two arms' seed streams merely diverge, and CP1 (≥ 1.05 × CONTROL) would measure seed noise at
≈ 5.8M decisions (≈ 6.6M worst case) — the M71 situation (an arm that is the control by construction).

(Deterministic evaluation reaches 10k more often than sampled training: M75 CP3 dev 5 / 48 Stage 3 episodes
truncated at 10k; M81 + shield 30 / 48.)

## Decisions

Step 0 read committed files only (0 decisions). The local pre-preregistration checks (window restore of lineage 48500,
digest-checked) were started and then stopped when the segment analysis showed the arm is inert: **50,176 decisions**
charged (`checks/aborted_checks_budget.json`: one restore phase complete + one reserved/killed), nothing kept from them.

## For the supervisor (re-plan options; untested)

H88 needs Stage 3 training data from k ≥ 10,000. Options that would actually produce it:
1. **Late-start rollouts:** start (a share of) Stage 3 training episodes from states at k ≥ 10,000 — e.g. replay the
   committed deterministic dev/val Stage 3 episodes that passed 10k (M75 V / M85 / M81 runs) to a late decision and
   reset there (M67's DemoStartEnv mechanism, digest-checked prefixes), with the 20k cap.
2. **Longer phases or one-episode Stage 3 phases** so a continued episode is not cut at 25,088, combined with (1).
3. **Shield-executed Stage 3 rollouts** (M87-style) to survive past 10k more often under sampling.
The CP1 / CP2 criteria of the brief can stay as written for any of these.
