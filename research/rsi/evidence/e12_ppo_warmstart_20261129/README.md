# E12 / M12 — PPO v2.1 warm-start from the E8 DAgger students (lane A)

Brief: `claude/taisei-rsi-worker-brief-20261129-e.md` task M12 (carried unchanged into -f and -g). Preregistration: ledger **T-20261128-86** (commit de2e6dd). Script: `research/rsi/e12_ppo_warmstart.py`; tests `research/rsi/test_e12_ppo_warmstart.py`.

## Verdict (preregistered rules): **H12 FALSIFIED**

Mean paired change -13.7% (< +3%), and two children regress by more than 10% (48500 −24.8%, 48700 −14.5%). Mean of the child means 4650.9 (needed ≥ 5900). 0/3 children reach their parent. All 3 children FAIL FREEZE gate v2. Bombs 0.

| parent | parent (T-73 re-eval, unmasked) | parent + wall mask | child (E12, masked) | Δ vs T-73 | seeds improved | beyond-teacher child / parent | gate v2 |
|---|---|---|---|---|---|---|---|
| 48500 | 5173.8 | 5171.6 | **3888.8** | -24.8% | 3/16 | 2 / 3 | FAIL |
| 48600 | 5547.1 | 5320.3 | **5451.6** | -1.7% | 8/16 | 3 / 3 | FAIL |
| 48700 | 5392.3 | 5314.5 | **4612.4** | -14.5% | 5/16 | 1 / 4 | FAIL |

Mean alive frames over dev seeds 42152–42167 (16 episodes each, deterministic argmax, skills NONE). Every episode in every arm is a 3-death game over (0 clears, 0 10k timeouts). The unmasked parent re-evaluation reproduced T-73 **per seed, 48/48** (pipeline check).

**The wall mask alone does not explain anything:** the masked parents are within −0.04% / −4.1% / −1.4% of their unmasked values, so the children's losses come from the PPO fine-tuning.

## Secondary outcome (preregistered): unjustified stays rose, not fell

| candidate | stay | teacher-shadow stay | unjustified stay | jitter | teacher-shadow jitter | max streak under threat | gate v1 | gate v2 |
|---|---|---|---|---|---|---|---|---|
| child_48500 | 0.565 | 0.500 | 0.0713 | 0.084 | 0.005 | 60 | FAIL | FAIL |
| child_48600 | 0.525 | 0.410 | 0.0740 | 0.102 | 0.007 | 37 | FAIL | FAIL |
| child_48700 | 0.514 | 0.474 | 0.0758 | 0.110 | 0.004 | 49 | FAIL | FAIL |
| parent_48500 | 0.725 | 0.563 | 0.0662 | 0.019 | 0.006 | 48 | FAIL | FAIL |
| parent_48600 | 0.703 | 0.572 | 0.0448 | 0.025 | 0.007 | 40 | FAIL | FAIL |
| parent_48700 | 0.670 | 0.567 | 0.0329 | 0.032 | 0.006 | 60 | FAIL | FAIL |
| parent_masked_48500 | 0.719 | 0.567 | 0.0706 | 0.020 | 0.006 | 48 | FAIL | FAIL |
| parent_masked_48600 | 0.715 | 0.587 | 0.0410 | 0.022 | 0.007 | 40 | FAIL | FAIL |
| parent_masked_48700 | 0.673 | 0.574 | 0.0315 | 0.033 | 0.006 | 40 | FAIL | FAIL |

PPO v2.1 cut the raw stay rate (0.67–0.73 → 0.51–0.57), but the share of stays the risk model rates as clearly worse went **up** for every child (0.066 → 0.071, 0.045 → 0.074, 0.033 → 0.076), and jitter rose from 0.02–0.03 to 0.08–0.11 (child-48700 fails the new jitter rule as well). The −3.0 stay penalty did not teach "move when it matters"; the children stay less often but at worse moments.

## Training diagnostics

| child | training decisions | EV on first post-warm-up rollout | EV last-10 mean | shaping share | KL to parent first / mean / last | candidate decisions |
|---|---|---|---|---|---|---|
| 48500 | 100,000 | 0.163 → extended +20k | 0.311 | 4.45% | 0.013 / 0.340 / 0.550 | 165,420 |
| 48600 | 80,000 | 0.529 | 0.650 | 4.32% | 0.018 / 0.409 / 2.206 | 170,425 |
| 48700 | 80,000 | 0.314 | 0.201 | 4.50% | 0.014 / 0.442 / 2.994 | 156,999 |

- Shaping share ≈ 4.3–4.5% of |reward| (target ~5%; below the 25% flag). Reward totals per child are in `result.json` (`reward_component_totals_unscaled`).
- The brief's fallback fired for 48500 (EV 0.163 < 0.2): warm-up and budget extended once by 20,000 to 40,000 / 100,000, recorded in `train.jsonl` before evaluation.
- KL to the parent grows as the anchor decays (0.1 → 0.01): final KL 0.55 / 2.21 / 2.99 nats per decision (max 1.24 / 2.21 / 2.99). The policies drift far from the students, and the drift is not toward better survival.
- Training-rollout episode lengths (`curve_mean_finished_episode_alive_frames`) are noisy, with no upward trend within 60–80k PPO decisions.

## M2 agreement (child of 48700, seeds 42152–42154, e8a metrics as T-73)

| | exact agreement | high-regret (> 5) | pre-hit high-regret | away-from-hit high-regret |
|---|---|---|---|---|
| parent 48700 (= T-73) | 0.6343 | 0.1098 | 0.5148 | 0.0958 |
| child 48700 (E12) | 0.5122 | 0.1779 | 0.6685 | 0.1494 |

All 16 seeds: child exact agreement 0.426, high-regret 0.271 (parent 0.639 / 0.109).

F2: the divergence step child vs parent is constant per child across all 16 seeds (360 / 354 / 349), as in E8/E9.

## FREEZE gate v2 backfill (information only, committed with the preregistration)

`gate_v2_backfill.json`: gate v2 re-computed on the committed M10 and E11 traces. It closes both loopholes: E1-repro and the 3 E11 v1 policies (wall-pinned, outward 0.89–0.99) move from PASS to FAIL; the E11 v2 policies fail on jitter (0.28–0.59 vs teacher shadow ≤ 0.018); the teacher still PASSES.

## Budget and provenance

- Candidate decisions (training + evaluation, incl. failed attempts): child 165,420 / 170,425 / 156,999; report-only parent arms 85,980 / 91,953 / 89,477 and masked 85,946 / 88,325 / 108,232 (the last includes 2 × 10,000 charged for two interrupted episodes, see below). All ≤ 250,000. Longest job 1,645 s (child-48500 training). Sealed seeds 43000–43099 not used; training game seeds 47000+.
- Engineering checks before preregistration (disclosed in T-86): validate_rebuilt_sim 6/6 PASS; G0 E8 child-48700 on 42152 = 5544 (5,744 decisions); a 2,560-decision v2.1 training smoke on game seeds 47900+.
- Library sha256 d875a7e4… (new build in this session; behaviour confirmed by validation, G0, and the 48/48 per-seed T-73 reproduction). torch 2.9.1 CPU, 2 cores (`provenance.json`, `provenance_start1.json`).
- Build note: gettext could not be installed (apt unreachable through the sandbox proxy), so `msgfmt`/`xgettext` were replaced by small shims (Babel .po → .mo; `F_()` string extraction for `format_string_list.c`). They affect translation catalogues only.

## Deviations from the run plan (orchestration only; no change to design, seeds, budget or criteria)

1. **Scheduling stall, restart at 17:40 SGT.** The first orchestrator ran the budget-gated tail of child-48500's evaluation on the training thread, so the training of 48600 and 48700 waited behind the whole evaluation queue. I killed the orchestrator and two in-flight report-only episodes (`parent_masked_48700` seeds 42153/42154). Both are charged their 10,000 cap in `jobs.json` (rc `interrupted_by_operator`) and were rerun. I restarted with a resume-safe orchestrator (jobs already recorded with rc 0 are not repeated; tails no longer block training). No child job was interrupted. The code change is in `cmd_run` only.
2. **Size control.** After finalize, traces were compacted twice, and both steps are exact for every reported number (`recompute` reproduces `result.json`):
   - risk scores → {best, chosen, argmax};
   - the per-step policy diagnostics no analysis uses (entropies, max probabilities, argmax/guard fields) were dropped.

   Full traces are kept for the 48700 candidates on 42152–42154. `compaction.json` lists the sha256 values before and after the second step. 42 MB total.

No training dataset is committed (PPO rollouts are not stored), so no DATASET_CARD applies. The `model.pt` files are not promoted.

## Reproduce

`python research/rsi/e12_ppo_warmstart.py recompute research/rsi/evidence/e12_ppo_warmstart_20261129` → `{"result_reproduced": true}`; `sha256sum -c SHA256SUMS`.
