# M16: oracle hit-detection fix and corrected label-quality re-audit

Preregistration: ledger **T-20261128-89** (brief 2026-11-29-g, task M16). It fixes supervisor finding SV-1, confirmed in T-20261128-88: Taisei raises the deaths counter 12 frames after the hit, so M13's oracle missed hits at continuation frames 49–60.

- **Code.** `research/rsi/oracle_lookahead.py`, run with `--task M16`:
  - hit rule `alive_drop`: death is the first frame where `skill_state[0]` drops, or the counter rises, or the game is LOST;
  - pre-hit windows are anchored on the hit transition.
- **Tests.** Regression tests are in `test_oracle_lookahead.py`. With a fake env, a hit at t = 55 with the counter rising at t = 67 gives death frame 55, and a hit at t = 10 gives 10.
- **M16's verdict supersedes M13's** for all downstream decisions.

## Result

| Check / measure | M16 (fixed) | M13 (counter rule, provisional) |
|---|---|---|
| Fidelity, fork vs fresh (36 pairs; digest, digest-sequence sha256, alive, death frame, frames) | **36/36 PASS** | 36/36 |
| Pass-1 rollouts identical to M13's committed rollouts | yes (abort otherwise) | — |
| **Teacher oracle-fatal rate, pre-hit stratum** | **20/100 = 0.20 → MATERIAL** | 0.21 |
| Teacher, uniform / all | 0 / 0.10 (fatal labels that are stays: 4/20 = 0.20) | 0.01 / 0.11 (5/22) |
| E8 child-48600, pre-hit / uniform / all | 0.24 / 0.01 / 0.125 (stays 13/25 = 0.52) | 0.29 / 0.01 / 0.15 |
| Student-fatal where the teacher was safe / teacher-fatal where the student was safe | 8 / 3 | 11 / 3 |
| Teacher / oracle / student stay rate | 0.395 / 0.375 / 0.61 | 0.365 / 0.365 / 0.63 |
| Teacher–oracle agreement | 0.90 | 0.89 |
| **Pruned vs full oracle (200 states)** | **1/200 = 0.5% → M14 uses the pruned oracle** | 0/200 |
| Pruned oracle: frames per label, labels per CPU-second | 322, 5.47 (100-decision benchmark) | 310, 5.39 |
| Hindsight: share of M10 teacher labels within 120 decisions before a hit (vulnerable) | 0.046 with the hit anchor (0.041 with the counter anchor) | 0.041 |
| **H16 (preregistered rule)** | **INDETERMINATE** | — |

## Mechanism check (the 42 audit states shared with M13; 756 (state, action) outcomes)

- **Same continuations.** All 756 continuation digest sequences are identical to M13's, so only the labelling rule changed.
- **5 outcomes flip safe → fatal.** Their new death frames are 50, 52, 54, 55 and 56, all inside 49–60, as SV-1 predicts. 0 outcomes flip fatal → safe.
- **Fatal under both rules: 52 outcomes.** The death frame moves earlier by exactly 12 on every one of them.
- **Effect on labels.** The mean safe-set size changes by −0.12. No oracle label changes on the shared states.

**Why H16 is INDETERMINATE.**
- **The safe sets do shrink.** This part of H16 is confirmed.
- **The pre-hit rate does not rise.** It is 0.20 against M13's 0.21. This is a comparison between different samples: the hit anchor changes the pre-hit pool (1,440 vs 1,296 states), so the seeded sample differs and only 7 pre-hit states are shared.
- **The fix is small at this sampling.** The SV-1 bias is real, but on these states it changes 5 of 756 outcomes and no oracle label.

## Selection and budget

- **Audit states.** 200 alive, vulnerable states (100 pre-hit, 100 uniform), selection seed 1313, 36 fidelity pairs and 100 benchmark decisions. 42 of the audit states are shared with M13.
- **Decisions.**

  | Item | Decisions |
  |---|---:|
  | pass 1 | 18,662 |
  | replay | 18,662 |
  | lookahead frames | 248,158 |
  | fidelity | 106,638 |
  | **Total** | **392,120** |

  The brief's stop was 300k. The design it requires costs more, and the preregistration states this reason. The hard stop was 450k (worst case 413,962), far below the §4a soft limit. No failed attempt.
- **Time.** The longest job took 32 s, and the whole run 2 min.
- **Seeds.** Training seeds 47000–47003 only. No dev evaluation seed or sealed seed was used.

## Caveats

- **What "safe" means.** "Safe" means alive at 60 frames under the teacher continuation after an 8-frame hold.
- **Stratified sample.** The sample is stratified, and it covers one student on 4 seeds.
- **The danger threshold is still loose.** A teacher max score below −1 holds on 61% of decisions.
- **M14 labelling scale.** It is unchanged from M13: about 322 frames per pruned label, so 80k labels need about 25.7M frames. That is above M14's 10M per-candidate cap.

## Reproduce

`python research/rsi/oracle_lookahead.py recompute --out-dir research/rsi/evidence/m16_oracle_hitfix_20261129` reproduces `result.json`, `oracle_labels.jsonl.gz` and `DATASET_CARD.json`, and checks `SHA256SUMS`. The M13 evidence still recomputes identically with the same code. Library sha256 `b4319509…`.
