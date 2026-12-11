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
