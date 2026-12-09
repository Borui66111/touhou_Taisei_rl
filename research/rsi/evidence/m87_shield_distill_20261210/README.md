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
