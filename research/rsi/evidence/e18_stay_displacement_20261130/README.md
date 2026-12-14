# E18 / M28 — PPO v2.2: displacement-keyed stay penalty (lane B, 2026-11-30)

Brief `claude/taisei-rsi-worker-brief-20261130.md` §M28. Preregistration **T-20261128-116** (commit 7cc6f7b);
result event in the ledger (next after T-20261128-117). Driver `research/rsi/e18_stay_displacement.py`.

## Verdict: **H28 FALSIFIED** (preregistered rule: the jitter rule fails on 3/3)

8-seed means, dev seeds 42152–42159, deterministic, wall mask on, skills NONE (control = committed E16 FIXED, T-20261128-109):

| torch seed | E16 FIXED | V22 | ratio | jitter (limit ≈ 0.105) E16 → V22 | unjustified stay (limit 0.02) E16 → V22 | stay rate E16 → V22 | gate v2 |
|---|---|---|---|---|---|---|---|
| 48800 | 1401.4 | 1536.3 | 1.096 | 0.307 → **0.160** | 0.184 → 0.336 | 0.306 → 0.584 | FAIL |
| 48900 | 1982.3 | 2250.9 | 1.136 | 0.286 → 0.290 | 0.134 → 0.089 | 0.142 → 0.194 | FAIL |
| 49000 | 1973.0 | 2398.3 | 1.216 | 0.369 → **0.130** | 0.138 → 0.412 | 0.164 → 0.579 | FAIL |
| arm | 1785.5 | **2061.8** | **1.155** | pass 0/3 | pass 0/3 | | |

- Survival goes up on all 3 seeds (paired seeds better 5 / 4 / 5 of 8), but the criteria are jitter + unjustified stay + survival, and the jitter rule fails 3/3, so the verdict is FALSIFIED (fallback: *dithering is not a reward loophole either*).
- 42160–42167, reported separately: 1519.3 / 2216.1 / 2724.8.
- Bombs 0. All 24 episodes end in a 3-death game over (0 clears, 0 timeouts). Fatal outward-wall commands with the mask on: 0.
- Mask-intervention at evaluation: 0.201 / 0.120 / 0.326 (E16: 0.383 / 0.348 / 0.482).

## Mechanism (report only)

- Per-frame jitter (= per-decision reversal at k = 1) roughly halves on 48800 and 49000. On 48900 it does not move.
- Two policies (48800 and 49000) respond by issuing the stay **command** much more often (stay rate ~0.58, vs a teacher shadow of 0.04–0.09). Their gate unjustified-stay rate therefore rises to 0.34 and 0.41. v2.2 made the dither no cheaper than a plain stay, and these two policies switched to the plain stay.
- Training share of decisions on which the v2.2 term fires, whole run (first 10% → last 10% of rollouts):
  - 48800: 0.075 (0.094 → 0.085)
  - 48900: 0.061 (0.065 → 0.062)
  - 49000: 0.069 (0.095 → 0.051)
  - The share does not fall to ~0. The policies keep paying the penalty.
- v2.1 counterfactual share (the command rule on the same steps): 0.058 / 0.080 / 0.057.
- Stay component as a share of |return|: 0.138 / 0.118 / 0.127. For E16 it was 0.048 / 0.046 / 0.031, so the penalty is now ~2.5–4× more present in the return.
- EV over the last 10 updates: 0.70 / 0.02 / 0.74 (E16: 0.58 / 0.51 / 0.76).
- Survival slope over the last 25% of training: −69 / −11 / +65 alive frames per 100k.
- Training-time mask activity: 0.28 / 0.24 / 0.26.

Mask-OFF evaluation (report only, 42152–42159; reference is the M26 mask-off result for E16 FIXED):

| | mean alive | outward-command rate | fatal outward-wall deaths |
|---|---|---|---|
| V22 | 1509.5 / 3324.8 / 1842.6 | 0.312 / 0.407 / 0.239 | 11 / 4 / 7 |
| E16 FIXED (M26) | 1656.8 / 2821.1 / 1560.8 | 0.440 / 0.408 / 0.630 | 7 / 7 / 8 |

Gate v2 with the mask off: FAIL 3/3.

## Integrity

- Determinism check before preregistration (`checks/`, `checks/SHA256SUMS.prereg`): E16 fixed_48800 was re-trained with the current code (v2.1) for 40 rollouts = 20,480 decisions. All 40 train-log rows match the committed E16 log on every key, including `reward_components` and `train_mask_activity`. This is also the native v2.1 bit-identity regression for the env.py change. A pure fuzz test (4,000 cases) compares the function against a frozen copy of the pre-M28 `reward_v2_components`.
- d = 5.625 px comes from the pinned Taisei 5668c41b source:
  - `src/plrmodes/reimu.c:39-41`: PLR_PROP_SPEED is 5.625 unfocused and 2.5 focused;
  - `src/player.c:1342-1352`: the input direction is normalised;
  - `src/player.c:171-179`: the move is scaled by the speed and the position is clamped.
- Run: 75 jobs, all rc 0, longest job 1,737 s (< 2 h).
  - Phase 1 (training only, launched 03:10 SGT) ran until ~04:09.
  - Phase 2 (evaluations) started after the SGT-day total was re-checked: ≈ 15.8M + M27 actual 5.02M + lane B 3.02M ≈ 23.9M, + phase 2 ≤ 0.72M, so < 40M.
- Decisions: per candidate 1,041,320 / 1,067,134 / 1,060,525 (cap 1.2M). Total 3,168,979, plus 22,528 of engineering before preregistration (detcheck 20,480 + v2.2 smoke 2,048 on seeds 47900+).
- Aggregation fix after the native work (disclosed): the first `finalize` crashed because the mask-off traces are stored compacted (E12/M26 format). `_eval_block` now expands them, as M26 does, and `finalize` was re-run on the unchanged native outputs. `recompute` reproduces result.json.
- Library sha256 e41b92e8…, torch 2.9.1+cu128 CPU, Python 3.13. validate_rebuilt_sim 5/5 PASS.

## Files

- `result.json`, `jobs.json`, `provenance.json`
- `checks/`
- `v22_<seed>/`: `model.pt` (not promoted), `train.jsonl`, `eval_<seed>.{trace,report}.jsonl.gz` (mask on, full traces), `maskoff_<seed>.*` (compacted traces), native stderr logs
- `SHA256SUMS`

To reproduce: `python3 research/rsi/e18_stay_displacement.py recompute research/rsi/evidence/e18_stay_displacement_20261130`
