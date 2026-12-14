# M13: simulator-verified lookahead oracle (fidelity, teacher label-quality audit, pruned-oracle benchmark)

Preregistration: ledger **T-20261128-85** (briefs 2026-11-29-e and -f, task M13). Code: `research/rsi/oracle_lookahead.py`, `research/rsi/oracle_nothreads.c`, `research/rsi/test_oracle_lookahead.py`. Worker lane B, 2026-11-29.

## Result

| Check / measure | Value |
|---|---|
| Fidelity, fork child vs fresh process (36 states; digest at H, per-frame digest-sequence sha256, alive, death frame, frames) | **36/36 match, PASS** |
| Labelling-process digests vs the normal pass-1 rollout (every step, 4 seeds) | identical; threads before every fork = 1 |
| **Teacher oracle-fatal rate, pre-hit stratum (100 states)** | **0.21 (21/100) → decision rule: MATERIAL (≥ 10%)** |
| Teacher oracle-fatal rate, uniform stratum (100) / all 200 | 0.01 / 0.11 |
| Share of oracle-fatal teacher labels that are stays | 5/22 = 0.23 |
| Teacher stay rate / oracle stay rate (200 states) | 0.365 / 0.365 (teacher–oracle agreement 0.89) |
| E8 child-48600 oracle-fatal rate, pre-hit / uniform / all | 0.29 / 0.01 / 0.15 (19/30 fatal student actions are stays; student stay rate 0.63) |
| Overlap | of 30 fatal student actions, 19 also have a fatal teacher label; 11 are student errors where the teacher was safe |
| Empty safe sets / mean safe-set size | 0 / 15.5 of 18 (8.95 on the 22 teacher-fatal states) |
| Hindsight (M10 teacher traces, seeds 47000–47003, 14,000 decisions, 5 teacher deaths) | 4.3% of labels (4.1% of vulnerable ones) lie within 120 frames before a teacher death |
| **Pruned vs full oracle (200 audit states)** | **0/200 differ → M14 uses the pruned oracle (≤ 2%)** |
| Danger states (teacher max score < −1) | 61.2% of all 18,662 rollout decisions (67.1% of vulnerable ones); 174/200 audit states |
| Pruned oracle, production mode (300 uniform decisions) | 310 lookahead frames/label; 5.4 labels per CPU-second; 9.9 labels per wall-second on 2 cores; differs from the teacher label on 3.0% |
| Full oracle | 1,080 frames/label; 1.56 labels per CPU-second (children); ~1,690 lookahead frames per CPU-second |

All four student rollouts are 3-death game overs (alive frames 2,500 / 6,637 / 4,366 / 4,359). No dev evaluation seed (42152–42167) or sealed seed (43000–43099) was used for any label.

## Method

- **States.** E8 child-48600 (`bdd42705…`), deterministic argmax, skills NONE, Stage 1 Easy, 10k frames, the exact `torch_ppo.evaluate` path, on training game seeds 47000–47003. The selection (seed 1313, pure, reproduced by `finalize`) has 200 alive, vulnerable decision states: 100 from the 120 decisions up to and including a student death, and 100 uniform over the remaining vulnerable states.
- **Oracle.** At each audit state the labelling process forks once per action (18). Each child holds the action for K = 8 frames, then follows `risk_aware_action` to H = 60 frames. A death is a deaths-counter increase or LOST.
  - Safe set = the actions alive at H.
  - Oracle action = the first teacher-score argmax within the safe set (latest death frame if the set is empty).
  - Pruned oracle: in a danger state, the same rule over the teacher's top 8 actions plus stay (action 0); otherwise the teacher's label.
- **Single-thread rule.** Native Taisei normally starts 5 helper threads (Log queue and 4 `taskmgr:global` workers). The labelling processes therefore run with `TAISEI_LOG_ASYNC=0` and the LD_PRELOAD shim `oracle_nothreads.c`.
  - The shim refuses only those thread names, so Taisei takes its own synchronous fallback. The simulator library is not modified.
  - Equivalence is checked, not assumed. Every labelling-process step digest equals the normal multi-threaded pass-1 rollout, the teacher scores match at every labelled state, and the fidelity fresh processes run the normal multi-threaded build.
- **Fidelity.** 36 (state, random action) pairs. Each fresh process does `reset(seed)`, replays the digest-checked prefix, then runs the same continuation.

## Attempt 1: infrastructure failure, disclosed

The first `run` (08:50–08:52 UTC) completed every rollout and label job (rc 0). Its fidelity stage then aborted: `fidelity_47000_2601_0` segfaulted (rc −11) during native teardown at interpreter exit, after it had written its output. The cause is a multi-threaded teardown race at exit.
- **Fix (mechanics only).** The fidelity mode now fsyncs its output and leaves with `os._exit(0)`.
- **Re-run.** `fidelity-stage` re-ran all 36 fidelity jobs (08:54 UTC). Attempt 1's `jobs_attempt1.json` and its 19 partial outputs are kept in `fidelity_attempt1/`, and all 19 are identical to attempt 2's.
- **Cost of the failed attempt.** 60,188 decisions, plus at most 10,060 for one in-flight job that was killed.

## Budget

| Item | Decisions |
|---|---:|
| pass-1 rollouts | 18,662 |
| pass-2 replay | 18,662 |
| lookahead frames (216,000 full + 92,937 pruned benchmark) | 308,937 |
| fidelity attempt 2 | 100,632 |
| **Subtotal** | **446,893** |
| failed attempt 1 (upper bound) | ≤ 70,248 |
| disclosed pre-registration engineering checks | 13,408 |
| **All-in** | **≤ 530,549** |

That is under the 1.5M preregistered hard stop and the 5M soft limit. The longest job took 40 s, and the whole run about 5 min of wall time.

## Caveats

- **Stratified rates.** The sample is stratified, so these are stratum rates, not population rates.
- **What "safe" means.** "Safe" means alive at 60 frames under the teacher continuation after an 8-frame hold. Later deaths are unseen, and a better continuation could rescue some "fatal" actions.
- **The danger threshold is loose.** A teacher max score below −1 holds on 61% of all decisions, because position and motion costs alone often exceed 1. The pruned oracle therefore saves only 3.5× over the full one.
- **Scale for M14 (supervisor decision).** Full on-policy labelling at E9's 4 × 20k = 80k labels per candidate would need about 80k × 310 ≈ 24.8M lookahead frames. That is above M14's 10M per-candidate budget, and about 4.1 CPU-hours.

## Reproduce

`python research/rsi/oracle_lookahead.py recompute --out-dir research/rsi/evidence/m13_oracle_lookahead_20261129` reproduces `result.json`, `oracle_labels.jsonl.gz` and `DATASET_CARD.json`, and checks `SHA256SUMS`. Library sha256 `b4319509…`; provenance is in `jobs.json`.
