# M106 — learned Bomb: distil the fixed M98 Bomb rule into the policy's skill head (lane A, LONG)

Brief: `claude/taisei-rsi-worker-brief-20261211-c.md`, task M106 (rank 1, lane A; supervisor Cycle 65).
Driver: `research/rsi/m106_learned_bomb.py` (thin wrapper over pinned `m90_scale_distill.py` 9ec04264…; pins
`tti_shield_bomb.py` c3c14a5b…, `tti_shield_ext.py` 4690b012…, `m98_shield_bomb.py` f40ef906… — none edited).
Tests: `research/rsi/test_m106_learned_bomb.py` (18).

## Preregistration (M106 preregistration; written before any counted episode)

**H106:** supervised skill labels from the fixed M98 Bomb rule, added to the M87 shield-distillation recipe, give a
**learned-only** policy (no shield, no rule at test time; the policy's own skill head decides Bombs, stock-masked) that
survives Stage 3 Easy better than the same recipe without Bomb labels.

**Design (single factor; matched compute).** Parent per lineage (48500 / 48600 / 48700) = M87 ARM index-71 chain state
(`m90.index71`: file == committed state == runner manifest); the FIFO window of indices 64–71 restored by `m90.prepare`
(digest-checked replay of M87 ARM's committed steps logs). Two arms, indices 72–89, everything else the M87 ARM recipe
(lr 1e-4 with the saved Adam, γ .999, GAE .95, entropy .01, movement aux CE λ 1 / batch 64 / FIFO 200k, labels v3.1
on Stage 3 Easy (even index, 10k cap) / v3-m3 on Stage 1 Normal (odd index, 20k cap), wall mask on, torch seed
100 p + j (+ the M87 offset), same rollout seeds in both arms (episode counter restarted at 0)):
- **CONTROL** — every rollout decision through S30F (`tti_shield_ext.shield_action_ext(h = 30, fallback = True)`)
  wrapped by `tti_shield_bomb.BombGuard` with `BombState(enabled = False)` and executed through the pinned
  `tti_shield_bomb.make_bomb_env` (= the M98 CONTROL stack); the policy's movement is sampled first, the shield's
  action is executed and stored with its log-probability under the policy (post-posed update, as M87); aux movement
  label = the shield's action on overrides; **skill forced NONE** (as M87).
- **ARM-B** — identical stack with `BombState(enabled = True)` = the M98 rule (S30F fallback AND t_new ≤ 10 AND stock > 0
  AND no Bomb active → Bomb on the same step, issued by the pinned Bomb env). The skill head is **unforced** (native
  `skill_action_mask` only). **How rule-overridden skills enter the PPO loss:** the policy's skill is sampled first
  (same RNG use as CONTROL), then the executed skill is the rule's — 1 on a rule-Bomb decision (rule request AND Bomb
  valid under the native skill mask), else 0 — and the EXECUTED skill is stored with its log-probability under the
  policy's masked skill distribution, exactly as M87 stores shield-overridden movement. **Aux skill label** = 1 on
  rule-Bomb decisions, 0 on all other decisions. **Class weight:** per PPO minibatch the skill CE (λ 1, masked by
  the decision's native skill mask) is taken over 64 states drawn uniformly from the arm's own labelled decisions of
  indices 72..j−1 (FIFO 200k) **plus 8 label-1 states drawn with replacement** from them (positive oversampling;
  none while no label-1 state exists); own RNG `default_rng([p, j, 106])`. The skill aux is active from index 73.
- **Seeds (lane A, scanned free):** rollouts 136000–136249 (48500), 136250–136499 (48600), 136500–136749 (48700);
  validation S3 Easy 136800–136807, S1 Hard 136850–136857, S1 Easy guard 136900–136903 (each lineage); pipeline
  136790–136799 (checks only, never counted); 136750–136999 never a rollout seed. Dev 42152–42167 only in CP2;
  sealed never.
- **Execution:** runners (M80 fan-out), one job per lineage, both arms on the same runner (`m106-cp1-20261211`):
  window → both chains 72→89 in parallel; at index 80 both models validated on spare slots. Indices 81–89 train in the
  same job (the FIFO window is not committed, as M90); index-89 models are evaluated only after an unambiguous CP1
  pass recorded in the ledger (`m106-cp2-20261211`).

**Evaluation (learned-only, no shield, no rule):** M87 CP2's dev child (`m54` episode child = `torch_ppo.evaluate`,
deterministic argmax, wall mask on, M56 difficulty observer, every cap 20,000), skill **unforced** = argmax of the
native-masked skill logits (ARM-B), **forced** = NONE (CONTROL); a read-only observer records per decision the S30F
reason the shield would have given, the masked P(Bomb), and fails closed on a non-finite valid skill logit. Learned
Bombs are counted as **natively confirmed** Bombs (`bombs_used_delta > 0` skill events; equal to the report's
`bombs_used`). Stage 3 value = 20,000 if cleared else alive frames.

| CP | Content | Pass (all) |
|---|---|---|
| 1 | index 80, val learned-only: S3 Easy 20k (24), S1 Hard 20k (24), Easy guard (12); ARM-B skill unforced, CONTROL skill forced 0 (+ CONTROL unforced, report) | ARM-B S3 val 20k arm mean ≥ 1.05 × CONTROL's; ARM-B learned Bombs per S3 episode in [0.3, 4.0]; ARM-B Easy guard ≥ 10/12 |
| 2 | index 89, dev 42152–42167, learned-only: S3 Easy 20k, S1 Hard 20k, Normal 20k, Easy 20k, both arms (ARM-B unforced, CONTROL forced) | **SUPPORTED** iff ARM-B S3 dev 20k arm mean ≥ 1.10 × CONTROL's AND ≥ 8,861.31 (M87 ARM-71, exact 141,781 / 16) AND ARM-B Normal ≥ 42/48 AND Easy ≥ 46/48. **FALSIFIED:** CP1 FAIL or CP2 S3 ratio < 1.02. Else INDETERMINATE. |

Arm mean = mean of the three per-lineage means. **Unambiguous CP1 (self-continue to CP2):** ratio > 1.05 × 1.02, Bombs
per episode within [0.306, 3.92], Easy ≥ 11/12; a pass that is not unambiguous → stop and wake the supervisor; CP1
FAIL → H106 FALSIFIED (brief fallback: the "no escape" signal is not learnable from the policy's observation at this
budget). CP2 primary entries: ARM-B S3 / Normal / Easy, CONTROL S3; report (cut first): both arms S1 Hard, CONTROL
Normal / Easy.

**Report (mechanism):** Bomb precision = share of learned Bombs within 30 decisions before a decision whose read-only
S30F reason is "fallback"; wasted Bombs; learned-only S3 / Hard clears; deaths by class; per-index rule requests,
rule-Bomb labels, confirmed Bombs, override rate.

**Budget:** ≤ 10M decisions, hard stop 12M: checks 310,972 (≤ 330,000) + CP1 per-job hard stop 2,305,000 (window
200,704 + training 2 × 18 × 25,088 = 903,168 + validation worst 60 × 20,015 = 1,200,900) × 3 + CP2 per-job hard stop
1,580,000 × 3 = 11,985,000 worst case. ≤ 2 worker runs, ≤ 2 days, jobs ≤ 5.5 h.

## Step 0 / checks (before the preregistration; local, 2 cores; all PASS; 310,972 decisions)

`checks/checks.json`. Simulator library sha256 59f2b170… (build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim
PASS), torch 2.9.1+cu128 CPU, Python 3.13.18.
- Pins equal (m90 9ec04264…, m87 285a086b…, m75 934813a3…, tti_shield_bomb c3c14a5b…, tti_shield_ext 4690b012…,
  m98 f40ef906…); seed scan of 136000–136999 clean (16,630 evidence + 12,230 results files, ledger text 0 hits);
  seed audit OK; PARENT index-71 gates 3/3; window restore of 48500 (indices 64–71) digest-equal, 200,704 decisions.
- **(a)** parent skill head: all skill logits finite on 8,032 restored-window states; unmasked P(Bomb) mean 6.8e-8,
  max 5.4e-4, argmax NONE on all; masked logits finite at every decision of the pipeline episodes.
- **(b)** label pipeline: ARM-B smoke phase (index 72, Stage 3 Easy, 25,088 decisions, M61 smoke block 47900–47999)
  → 2 rule requests, both Bomb-valid, both natively confirmed, label 1 at exactly those decisions (19419, 24083);
  Bomb-env steps == request decisions; rows == steps log (movement and skill); CONTROL smoke (2,560) no request;
  ARM-B smoke index 73 (Stage 1 Normal, 2,560) trained with the skill aux (buffer 25,088 states, 2 positives; skill
  CE 2.24 → 0.21 over 5 updates).
- **(c)** learned-only unforced episodes (pipeline seeds, S3 Easy 20k): parent (136790) and the index-73 smoke model
  (136791) issued 0 Bombs (max masked P(Bomb) 3.6e-5 / 0.077); plumbing (never counted): the smoke model with its Bomb
  logit bias +30 (136792) issued 9 Bombs, **9/9 natively confirmed with a stock decrement**.
- Identity: PARENT 48500, skill forced, through the M106 val child == M92's committed PARENT CP1 val episode
  s1e 122940 (12,824 frames; every action and the report identical).

## CP1 result (index 80, val, learned-only) — PASS, unambiguous → CP2

Fan-out run **48755084613** (spec `m106-cp1-20261211` @ 46216fb8; 3/3 jobs rc 0, both chains 72→89 complete in every
lineage; 48500 Intel Xeon 8370C 2.80 h, 48600 Intel Xeon 6975P-C 1.67 h, 48700 Intel Xeon 6975P-C 1.68 h; outputs
`research/rsi/fanout/results/m106-cp1-20261211/`, manifests verified by `cp1-compute`). `cp1/cp1.json`,
`DATASET_CARD.json`.

| per lineage (S3 Easy val 20k mean, 8 seeds) | ARM-B unforced | CONTROL forced | learned Bombs (ARM-B) |
|---|---|---|---|
| 48500 | 11,769.50 | 9,729.63 | 13 |
| 48600 | 11,192.75 | 9,153.88 | 14 |
| 48700 | 12,477.88 | 9,995.50 | 18 |
| **arm mean** | **11,813.38** | **9,626.33** | **45 / 24 = 1.875 per episode** |

- **S3 ratio 1.2272 ≥ 1.05** ✔ (threshold 10,107.65; unambiguous > 10,309.80 ✔); ARM-B higher in 3/3 lineages.
- **Learned Bombs per S3 episode 1.875 ∈ [0.3, 4.0]** ✔ (unambiguous band [0.306, 3.92] ✔); every learned Bomb natively
  confirmed (`bombs_used` == confirmed skill events in every unforced episode).
- **ARM-B Easy guard 12/12** ✔ (unambiguous ≥ 11 ✔).
- → **CP1 PASS, unambiguous** → self-continue to CP2 (dev, index 89) per the preregistration.

Report: S3 clears 0/24 in every model (learned-only); S1 Hard 20k mean ARM-B 7,517.50 vs CONTROL 7,785.38 (0.966;
per lineage 7,890 / 7,796 / 6,866 vs 5,592 / 8,803 / 8,962), 0/24 clears each, ARM-B 13 Bombs; Easy deaths ARM-B 7 vs
CONTROL 2 (all 12 cleared in both). CONTROL unforced (report) is identical to CONTROL forced in every episode (its skill
head never takes a Bomb: 0 Bombs). Bomb precision (read-only S30F reason): 19 of 45 S3 learned Bombs within 30
decisions before a fallback decision (Hard 6 / 13). Training: rule-Bomb labels over indices 72–89 = 14 / 17 / 12
(48500 / 48600 / 48700), every one Bomb-valid and natively confirmed, 0 requests masked; CONTROL 0 requests; all 108
phase-row checks ok; S30F override rate at index 80 ≈ 3.2–3.4 % (ARM-B) vs 2.6–3.7 % (CONTROL) of alive decisions.

**Infrastructure note (report-only block, disclosed):** every S1 Hard val episode (72 = 8 seeds × 3 models × 3
lineages) ran to its end but its child exited rc 1 at the very last step: the pinned M56 difficulty stamp
(`m56._stamp_report`) has names only for Easy / Normal (`KeyError: 3`), so `<prefix>.difficulty.json` was not written.
The episodes' report, trace, fatal, skill and `m56meta.json` files (reported difficulty [3] at every decision) are
complete; `cp1-compute` reads the Hard block from them (`stamp_recovered_episodes`: s1h 72, s3e 0, s1e 0). The Hard
block is not part of any CP1 criterion. Fix before any CP2 episode: the val child now uses `stamp_report` (the same
stamp with the name table extended to Hard / Lunatic; tested). Their budget charge stays the worst case (20,015 each).

**Decisions:** CP1 jobs charged 5,952,453 (window 200,704 + training 903,168 + validation per job; the 72 Hard episodes
charged at 20,015 each); actual 5,079,891. M106 so far: checks 310,972 + CP1 5,952,453 charged = 6,263,425 (actual
5,390,863) ≤ 10M; CP2 per-job hard stop 1,580,000 keeps the total ≤ 11.0M charged (hard stop 12M).

## CP2 result (index 89, dev 42152–42167, learned-only) — H106 SUPPORTED

Fan-out run **48785032948** (spec `m106-cp2-20261211` @ 4dd8b39f, gated by the unambiguous CP1 event T-20261128-350;
index-89 models of both arms manifest-gated from `fanout/results/m106-cp1-20261211`; 48500 AMD EPYC 9V74 71 min,
48600 AMD EPYC 9V74 71 min, 48700 Intel Xeon 6975P-C 59 min; 384/384 episodes rc 0, 0 cut, 0 failed; difficulty
stamped by the fixed stamp, 0 recovered). `cp2/cp2.json` (`cp2-compute`).

| dev, 20k cap, learned-only | ARM-B (unforced skill) | CONTROL (skill forced NONE) |
|---|---|---|
| **S3 Easy 20k arm mean** (48500 / 48600 / 48700) | **13,576.00** (14,444.0 / 13,214.5 / 13,069.5) | **9,945.10** (10,373.4 / 9,459.9 / 10,002.1) |
| S3 Easy clears | **10/48** (4 / 3 / 3) | 1/48 (0 / 0 / 1) |
| S1 Normal clears | **47/48** | 48/48 (report) |
| S1 Easy clears | **48/48** | 48/48 (report) |
| S1 Hard clears / 20k mean (report) | 5/48 / 10,196.02 | 0/48 / 8,365.81 |
| Learned Bombs (S3 / Normal / Easy / Hard), all natively confirmed | 94 / 6 / 6 / 62 | 0 |

- **S3 ratio 1.3651 ≥ 1.10** ✔ (13,576.00 vs 1.10 × 9,945.10 = 10,939.61); ARM-B higher in 3/3 lineages.
- **S3 ≥ 8,861.31** (M87 ARM-71, best previously verified learned-only) ✔.
- **ARM-B Normal 47/48 ≥ 42** ✔; **Easy 48/48 ≥ 46** ✔.
- → **H106 SUPPORTED** (falsifier: ratio < 1.02 — not hit).

Report: learned Bombs ≈ 1.96 per S3 dev episode; Bomb precision (read-only S30F reason): 31 of 94 S3 learned Bombs
within 30 decisions before a fallback decision (Hard 35 / 62); S3 deaths ARM-B 128 vs CONTROL 143; integrity:
difficulty every decision = configured, CONTROL 0 Bombs, every learned Bomb natively confirmed (`bombs_used` ==
confirmed skill events). **These are learned-only Stage 3 Easy clears (10/48) — no shield and no rule at test time**;
earlier learned-only S3 dev results were 0/48 (M87 / M92).

**Decisions:** CP2 4,325,449 (≤ 3 × 1,580,000). **M106 total charged 10,588,874** = checks 310,972 + CP1 5,952,453 +
CP2 4,325,449 (actual 9,716,312: the 72 CP1 Hard episodes were charged 20,015 each); above the 10M budget on the
charged count only because of that worst-case charge, below the 12M hard stop on both counts. 1 worker run.
