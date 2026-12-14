# M87 — distil M81's test-time shield into the policy (lane B, G6 LONG)

Brief `claude/taisei-rsi-worker-brief-20261209-g.md` task M87 (rank 4, lane B, queued after M86; supervisor Cycle 52).
Driver `research/rsi/m87_shield_distill.py`, tests `research/rsi/test_m87_shield_distill.py`.

## Preregistration (written and committed before any training phase or validation episode)

**H87:** PPO rollouts executed through the shield, with the shield's action as the aux label on overridden decisions,
move the shield's survival gain into the policy (shield-free at test time).

**Design** (thin wrapper over lane A's `m75_scale_ppo.py`, sha256 pinned `934813a3…`, read only; through it the pinned
M68 / M67 / M61 phase process = the M75 recipe: M68 CONTROL anchored PPO, lr 1e-4 with the saved Adam restored, gamma
.999, GAE .95, entropy .01, aux CE λ 1, aux batch 64, FIFO 200k, labels v3.1 (Stage 3) / v3-m3 (Stage 1), indices
alternating Stage 3 Easy (even) / Stage 1 Normal (odd), wall mask on, skills NONE):
- **Parent (both arms):** M75's committed index-47 checkpoints `m75_arm_of_<p>/cp2_model_phase47.pt` (model + Adam;
  sha256 = `cp2_state_phase47.json`). FIFO window at index 48 restored as M75 CP3 does: `phase<i>.Y.npy` of indices
  0–39 from M75's committed labels (sizes only), X / M / Y of window indices 40–47 by M75's `restore --source m75`
  (digest-checked replay of M75's committed steps logs; fail closed). M75's files are only read.
- **Indices 48–71** (24 phases) per arm and lineage, the M75 phase child unchanged except: rollout seeds in lane-B
  blocks **119500–119599 (48500), 119600–119699 (48600), 119700–119799 (48700)** with the episode counter restarted at
  0 (the index-47 state is rewritten with `next_episode_index` 0), the same seeds in both arms; torch seed of index j
  = 100 p + j + 8,700,000 (both arms).
- **CONTROL:** recipe unchanged.
- **ARM:** every rollout movement action passes through the shield: the action sampled from the policy's masked
  distribution is the shield's `chosen` action; the rule is `research/rsi/tti_shield.py` unchanged (sha256 1ceaa6d4…
  pinned, h* = 30) on x = the exact input vector of the policy's forward pass for that decision and the masked
  distribution's logits; when it overrides, the executed action is the shield's, PPO stores that action with its
  log-probability under the policy's distribution (post-posed shield), and the decision's aux label is the shield's
  action. All other labels are unchanged. The policy sample is always drawn first (same RNG use as CONTROL). Each
  ARM phase checks (fail closed) executed == step move and label == shield action on every override; per-phase
  override telemetry is committed (`shield/phase<j>.json`).
- **Validation, policy only (no shield)**: M75's validation child (m54 episode child + M56 difficulty observer,
  deterministic argmax, mask on, skills NONE): Stage 3 Easy 10k **119200–119207**, Stage 1 Normal 20k
  **119300–119307**, Stage 1 Easy 20k guard **119400–119403**; val score = S3 mean + 1,000 × Normal clears (M75 rule).
- Dev seeds 42152–42167 only in a later, separately coded CP2 (after an unambiguous CP1 pass). Sealed seeds never.

**Checkpoints (criteria verbatim from brief -g):**

| CP | Content | Pass (all) | Cost |
|---|---|---|---|
| 1 | val, **policy only (no shield)**: Stage 3 Easy 10k 119200–119207 + Stage 1 Normal 20k 119300–119307 + Easy guard 4 seeds 119400–119403, both arms; val score = S3 mean + 1,000 × Normal clears (M75 rule) | ARM arm-mean val score ≥ 1.05 × CONTROL; ≥ 2/3 lineages improve; ARM S3 val ≥ 0.80 × index-47 val per lineage; Easy guard ≥ 10/12; Bombs 0 | ≤ 6M |
| 2 | dev 42152–42167, policy only, both arms: Stage 3 Easy 20k + Normal 20k + Easy 20k guard | **SUPPORTED** iff ARM dev S3 arm-mean 20k value ≥ 1.05 × CONTROL AND ARM Normal dev clears ≥ CONTROL AND ARM Easy ≥ 46/48. **FALSIFIED:** CP1 FAIL or CP2 S3 ratio < 1.00 | ≤ 3M |

Else INDETERMINATE. Readings fixed now: arm mean = mean of the 3 lineage val scores; a lineage "improves" iff ARM
val score > CONTROL val score; **index-47 val** = M75's committed CP2 Stage 3 val mean S on V per lineage (cp2/cp2.json:
8,167.25 / 6,919.875 / 8,408.625 → floors 6,533.8 / 5,535.9 / 6,726.9; different seeds from M87's val set — the
brief's quantity as committed, no extra episodes); Easy guard = the ARM's 12 Easy val episodes (clears); Bombs over
all val episodes of both arms. Self-continue to CP2 only on an unambiguous CP1 pass (> 2 % relative or ≥ 1 count per
condition); else stop and wake the supervisor. **Mechanism (report):** ARM override rate per phase (alive
decisions; should fall if distillation works), KL to parent (train logs), Stage 3 val deaths / fatal classes.

**Execution:** GitHub-hosted runners, M80 fan-out (per-vendor F0′): **one job per lineage running both arms** (same
CPU, CPU recorded), each chain atomic in its job (≤ 4.9 h wall, then the last completed index is committed; an
incomplete chain = CP1 incomplete → supervisor). Written deviation: the brief says "one chain per job" and "both arms
of a lineage on the same vendor"; a spec allows ≤ 3 jobs and runner vendors cannot be chosen, so both chains of a
lineage share one job (2 processes on 4 cores) to satisfy the same-vendor rule.

**Budget:** per job hard stop 2,050,000 (window replay 200,704 + training 2 × 24 × 25,088 = 1,204,224 + validation
worst 2 × 320,360) → CP1 line 6.15M, 2.5 % over the brief's ≤ 6M; written reason: the brief's estimate leaves out the
FIFO-window replay (0.6M for 3 lineages) needed to resume M75's recipe exactly. M87 total ≤ 9M; ≤ 2 worker runs; by
2026-12-13 18:00 SGT.

### Step 0 / checks (checks/checks.json; all PASS; 202,752 decisions charged to M87)
- Pins: `m75_scale_ppo.py` 934813a3… (lane A's file at base 57d3933c), `tti_shield.py` 1ceaa6d4….
- Seed audit (m61.seed_audit with M87's blocks): training blocks 119500–119599 / 119600–119699 / 119700–119799
  pairwise disjoint and outside every forbidden range (M87 val 119200–119499 added to the forbidden list of the
  training processes); torch seed offset 8,700,000.
- Window restore of lineage 48500 (indices 40–47, M75 `restore --source m75`): 8 × 25,088 = 200,704 decisions,
  0 digest mismatches.
- Smoke (index 48, Stage 3, 1,024 decisions each, M61 smoke block, from the same restored work-dir state): CONTROL and
  ARM ran; ARM shield consistency OK (executed == step move 1,024 / 1,024; label == shield action on all 4 overrides;
  override rate 0.39 % of alive decisions); both arms' step logs identical (moves + per-step digests) up to the ARM's
  first override (decision 704); no shield files in the CONTROL arm.

## CP1 attempt 1 — infrastructure failure (fixed; disclosed)

Fan-out run 48358813452 (spec `m87-cp1-20261210`, commit 58ca975c): in all three jobs (Intel Xeon Platinum 8573C /
Intel Xeon 6975P-C / AMD EPYC 9V45) the window replay passed (8 × 25,088 per lineage, 0 digest mismatches), then both
arms' index-48 phase processes exited with rc 1 after ~1.8 s: `torch_ppo.train` accepts a `game_seed_block` only if
the requested seed cycle base + k mod 1000 fits inside it (width ≥ 1,000), and M87's preregistered lineage blocks are
100 seeds wide. No environment reset happened in any phase process, so **no training seed was played and no
validation episode ran**. Charged (cp1/attempt1_infra_charges.json): 752,640 decisions = window replays 602,112 +
6 phase reservations of 25,088 charged at their worst case although unplayed.

Fix (orchestration only, `widen_request_block`): inside the phase process the lineage block is passed to torch_ppo
widened to (lo, lo + 999) for its request check only. Those requested values are never played: m61's SpyEnv checks
every request (== base + n mod 1000) and resets the game with the real seed `episode_seed(block, offset + n)` inside
the preregistered 100-seed lineage block, failing closed outside it; each phase records its played seeds
(`phases.jsonl` game_seeds) and the widened request range (`m87_seed_request/phase<j>.json`). Seeds, criteria, arms
and recipe are unchanged. Attempt 2 = spec `m87-cp1b-20261210`, same arguments. M87 budget after attempt 1: checks
202,752 + attempt 1 752,640 = 955,392 of 9M; CP1 line unchanged (6.15M) → ≤ 7.1M through CP1.

## CP1 result (attempt 2) — PASS, but not unambiguous → stopped for supervisor review

Fan-out run 48365445206 (spec `m87-cp1b-20261210`, commit 490420de): 3 jobs, one per lineage, both arms per job —
48500 Intel Xeon 6975P-C, 48600 AMD EPYC 9V45, 48700 AMD EPYC 9V74 (pinned math env; arms of a lineage on the same
CPU); wall 1.9–2.1 h; every chain reached index 71 (`checkpoint_ok`), consistency check OK in all 72 ARM phases;
outputs committed back under `research/rsi/fanout/results/m87-cp1b-20261210/` (chain dirs, models + Adam, steps /
labels / shield telemetry, validation episodes); manifests checked at collection; `cp1/cp1.json` is computed from
there (`m87_shield_distill.py cp1-compute`; the chain dirs are not duplicated into this folder).

| lineage | CONTROL val score (S3 mean / N clears / E clears) | ARM val score | ratio |
|---|---|---|---|
| 48500 | 16,393.5 (9,393.5 / 7 / 4) | 16,976.625 (8,976.625 / 8 / 4) | 1.036 |
| 48600 | 14,804.375 (7,804.375 / 7 / 4) | 16,545.125 (8,545.125 / 8 / 4) | 1.118 |
| 48700 | 15,768.0 (8,768.0 / 7 / 4) | 15,916.875 (8,916.875 / 7 / 4) | 1.009 |
| **arm mean** | **15,655.29** | **16,479.54** | **1.0526** |

Conditions: ARM arm-mean val score ≥ 1.05 × CONTROL — 1.0526 **PASS (margin +0.25 %)**; lineages improved 3 / 3
PASS; ARM S3 val ≥ 0.80 × index-47 val — 8,976.6 / 8,545.1 / 8,916.9 vs floors 6,533.8 / 5,535.9 / 6,726.9 PASS;
ARM Easy guard 12 / 12 PASS; Bombs 0 (both arms) PASS; fatal outward 0. **Unambiguous: no** — the ratio condition
clears by 0.25 % (< the 2 % rule: needed > 1.071), so per the session rule the task stops here for the supervisor
(CP2 dev eval not coded or run).

Report only: Stage 3 val deaths ARM 22 / 24 / 19 vs CONTROL 21 / 24 / 22; Stage 1 Normal val deaths ARM 3 / 8 / 10 vs
CONTROL 13 / 12 / 6; the ARM's Stage 3 mean is lower than CONTROL's on 48500 (8,977 vs 9,394) — its gain there is the
Normal clear. Mechanism: ARM rollout override rate on alive decisions, mean of the first vs last 4 Stage 3 phases
3.35 → 3.30 % (48500), 3.45 → 3.12 % (48600), 3.25 → 2.89 % (48700); Stage 1 phases 1.70 → 1.73 %, 1.88 → 1.60 %,
1.77 → 1.55 % — a small decline on 2 of 3 lineages.

**Decisions:** attempt 2 5,500,225 (window replays 602,112 + training 6 × 24 × 25,088 = 3,612,672 + validation
1,285,441) ≤ the 6.15M CP1 line; M87 total **6,455,617** (checks 202,752 + attempt 1 752,640 + attempt 2) of 9M.
Post-preregistration edits (orchestration / reporting only, disclosed): `widen_request_block` (attempt-1 fix, above);
`cp1_compute` reads the committed runner outputs instead of copies; criteria, seeds, arms and recipe unchanged.

## CP2 — continuation and Amendment A (written before any dev episode)

**Continuation:** the supervisor continued M87 under G6 rule 3 after the borderline CP1 pass (Cycle 53, brief
`claude/taisei-rsi-worker-brief-20261210.md`). **Amendment A (supervisor Cycle 54, brief
`claude/taisei-rsi-worker-brief-20261210-b.md`), quoted:** "CONTROL's Easy guard is dropped (it is report-only: the
SUPPORTED criterion uses ARM Easy ≥ 46/48 only). CP2 = ARM: S3 20k + Normal 20k + Easy 20k; CONTROL: S3 20k +
Normal 20k (240 episodes, policy only, index-71 models committed at CP1, sha-gated). CP2 hard stop 3.15M; M87 total
hard stop 9.65M (+7 % over 9M; reason: the attempt-1 infrastructure charge). Criteria unchanged (prereg
T-20261128-263)." The ledger addendum event **T-20261128-269** (kind experiment_plan, "M87 addendum (CP2 …") is appended in the same
commit as this section and the CP2 code; the driver refuses any dev episode until it is in the ledger.

**Criteria (unchanged, prereg T-20261128-263):** SUPPORTED iff ARM dev Stage 3 Easy arm-mean 20k value ≥ 1.05 ×
CONTROL AND ARM Stage 1 Normal dev clears ≥ CONTROL AND ARM Stage 1 Easy ≥ 46/48. FALSIFIED: CP2 S3 ratio < 1.00 (CP1
passed). Else INDETERMINATE. Readings fixed now: Stage 3 20k value = 20,000 if cleared, else alive frames
(clear-as-cap, QA-15); lineage mean over the 16 dev seeds, arm mean = mean of the 3 lineage means; clears pooled over
the 3 lineages (48 episodes per arm and block).

**Design (code `m87_shield_distill.py` modes `dev-episode` / `m87-cp2` / `cp2-compute`):** dev seeds 42152–42167;
models = the committed CP1 index-71 models `fanout/results/m87-cp1b-20261210/cp1-<p>/m87_<arm>_of_<p>/cp1_model_phase71.pt`,
gated (file sha256 = committed state sha256 = runner manifest line) — CONTROL 4aa7992b… / 695cb60d… / f6a024d5…,
ARM 4b7aa00d… / 257040a5… / 7cd7c4cc… (48500 / 48600 / 48700). Episode child = M75's validation child exactly as in
CP1 (`m75.cmd_val_episode` path: m54 episode child, deterministic argmax, wall mask on, skills NONE, M56 difficulty
observer failing closed on any difficulty change; Stage 3 Easy = difficulty 1, Normal = 2, Easy = 1) with the only
change the episode cap 20,000 for Stage 3 (Stage 1 was already 20,000). Policy only, no shield.
**Execution:** runners (M80 fan-out, per-vendor F0′), spec `m87-cp2-20261210`, one job per lineage running both arms'
episodes (80 per lineage: CONTROL 32, ARM 48), CPU recorded; per-job hard stop 1,050,000 (= 3.15M / 3). Each episode
reserves its worst case (20,015) only when it starts; when the job hard stop would be passed it waits for running
episodes and is cut only if nothing is running. Any cut episode is run by a round-2 spec whose per-job hard stops sum
to ≤ 3.15M − the round-1 charged total (never above the CP2 line); none of that changes what is measured.

**Projection (`cp2/projection.json`, from committed costs):** Stage 3 20k 13,167.5 decisions per episode (M86 CP1's
SHIELD-v1 mean on E28r at 20k — an upper-side proxy: those agents survive Stage 3 longer than the index-71 models'
10k val), Normal 20k 12,049.1 (larger M87 CP1 val arm mean), Easy 20k 12,327.6 (larger of M75 CP3 dev / M87 CP1 ARM
val) → **expected 3,012,515 ≤ 3.15M** (worst 4,803,600 is held by the hard stop). M87 through CP1 6,455,617 → ≤ 9,605,617
≤ 9.65M.

**Pipeline identity check (`cp2/identity/identity.json`, before the addendum, no dev seed):** the dev child on the
ARM 48500 index-71 model's committed CP1 validation episodes — Stage 1 Easy 119400 (the CP1 cap was already 20k: the
whole trace and report must be identical) and Stage 3 Easy 119200 (CP1 cap 10k: the first 10,000 decisions of the 20k
run must be identical); decisions charged to M87.

**Report (no scoreboard claim):** Stage 3 clears per arm at 20k, the 10k-truncated Stage 3 mean (10,000 if the episode
lasted ≥ 10,000 decisions, else alive frames; comparable to M75 CP3's 8,396.15), Normal clears / deaths, ARM Easy clears
/ deaths, deaths by fatal class and death decision indices, the ARM override-rate trend and rollout KL to the E28r
reference per index (CP1 chains), Bombs, fatal outward.

**Identity check result (PASS, 22,191 decisions charged to M87 → 6,477,808 before CP2):** Stage 1 Easy 119400 —
11,870 decisions, trace (actions + post states) and report (frames, alive, deaths, cleared, digest) identical to the
committed CP1 episode; Stage 3 Easy 119200 — first 10,000 decisions identical, the 20k run continued to 10,321
decisions (game over, alive 10,121, not cleared). Difficulty [1] every step. Local build: library aa3129d0…
(build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU, Python 3.13.

## CP2 result — **SUPPORTED** (final verdict H87, criteria unchanged from prereg T-20261128-263; ledger T-20261128-275 CP2, T-20261128-276 result)

Fan-out run 48404732275 (spec `m87-cp2-20261210` @ 0729427b): 3 jobs, one per lineage, both arms per job — 48500 AMD
EPYC 7763 (57.7 min), 48600 AMD EPYC 7763 (56.2 min), 48700 AMD EPYC 9V45 (36.6 min); pinned math env; 240 / 240
episodes rc 0, **0 cut, 0 failed**; reported difficulty = configured on every step of every episode; manifests checked;
`cp2/cp2.json` computed from `fanout/results/m87-cp2-20261210/` (`m87_shield_distill.py cp2-compute`), runners in
`cp2/runners.json`.

| lineage | CONTROL S3 20k mean | ARM S3 20k mean | ratio | Normal clears C / A (of 16) | ARM Easy |
|---|---|---|---|---|---|
| 48500 | 7,693.3 | 8,938.9 | 1.162 | 9 / 14 | 16 / 16 |
| 48600 | 6,905.9 | 8,336.3 | 1.207 | 14 / 16 | 16 / 16 |
| 48700 | 7,703.2 | 9,308.7 | 1.208 | 15 / 15 | 16 / 16 |
| **arm** | **7,434.15** | **8,861.31** | **1.192** | **38 / 45** | **48 / 48** |

Conditions: ARM S3 arm-mean 20k value ≥ 1.05 × CONTROL — 1.192 **PASS** (+13.5 % over the threshold); ARM Normal clears
≥ CONTROL — 45 vs 38 **PASS**; ARM Easy ≥ 46 / 48 — 48 / 48 **PASS** → **SUPPORTED**. 3 / 3 lineages improve on Stage 3.
**Report (no scoreboard claim):** Stage 3 Easy clears at 20k **0 / 48 in both arms** (every Stage 3 episode a game over:
144 deaths each arm; so the 20k value equals the alive frames). **10k-truncated Stage 3 mean: ARM 8,558.98, CONTROL
7,339.23** (M75 CP3's index-107 learned-only reference 8,396.15 — different agents, same dev seeds). Normal deaths
ARM 48 vs CONTROL 74; ARM Easy deaths 19 (10 / 3 / 6). Fatal classes Stage 3: ARM bullet-only 119, both 6,
laser-proximate 3, neither 16; CONTROL bullet-only 124, both 5, laser-proximate 2, neither 13. Bombs 0; fatal outward
0. Mechanism (CP1 chains): ARM override rate on alive Stage 3 rollout decisions, mean of the first vs last 4 Stage 3
indices 3.35 → 3.30 % / 3.45 → 3.12 % / 3.25 → 2.89 %, Stage 1 1.70 → 1.73 % / 1.88 → 1.60 % / 1.77 → 1.55 % (small
decline on 2 / 3); rollout KL to the E28r reference (first vs last 4 indices) CONTROL 0.559 → 0.664 / 0.580 → 0.620 /
0.580 → 0.614, ARM 0.661 → 0.652 / 0.624 → 0.798 / 0.646 → 0.827.
**Decisions:** CP2 2,520,466 (824,606 + 834,273 + 861,587) ≤ the 3.15M CP2 line; **M87 total 8,998,274** (through CP1
6,455,617 + identity check 22,191 + CP2) ≤ 9.65M hard stop (and ≤ the original 9M). Worker runs 2.
