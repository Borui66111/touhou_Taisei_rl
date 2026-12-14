# M15 / E14: PPO core fixes (separate actor/critic + running observation normalisation)

Preregistration: ledger **T-20261128-91** (brief 2026-11-29-f task M15, carried into -g). Code: `research/rsi/e14_ppo_core.py`, `my_test/native_rl/torch_ppo.py` (`RunningObsNorm`, `CoreSkillActorCritic`, `train(architecture=...)`), tests `research/rsi/test_e14_ppo_core.py`. Worker lane B, 2026-11-29.

## Verdict: H14 FALSIFIED (preregistered rule)

| Training seed | shared mean alive (42152–42159) | core mean alive | Core − shared |
|---|---:|---:|---:|
| 48800 | 1585.3 | 1455.9 | −129.4 (core loses) |
| 48900 | 2012.9 | **3526.8** | +1513.9 (core wins) |
| 49000 | 2689.9 | 1832.1 | −857.8 (core loses) |
| **Arm mean** | **2096.0** | **2271.6** | ratio **1.084** |

The rule says FALSIFIED if the core arm loses on at least 2/3 seeds, and it does (2/3). The ratio of 1.084 is also below the 1.3 that support would need.

**FREEZE gate v2 FAILs on all 6 candidates.** The main reason is jitter, i.e. direction reversals:

| Arm | Jitter rate | Unjustified-stay rate |
|---|---|---|
| core | 0.57 / 0.55 / 0.42 | 0.030 / 0.027 / 0.200 |
| shared | 0.24 / 0.34 / 0.50 | 0.287 / 0 / 0 |

The teacher-shadow jitter is about 0.01. Every episode ended in a 3-death game over: 0 clears, 0 Bombs, 0 fatal outward-wall commands.

## Secondary (preregistered)

- **Both arms reach the heuristic (1,654.8) at 1M.** Arm means are 2,272 (core) and 2,096 (shared). By candidate, 4 of 6 reach it; core 48800 (1,456) and shared 48800 (1,585) fall short.
  - This is the first time PPO from scratch has beaten the heuristic here. E11's v2 arm reached about 1,580 at 150k decisions with w = 1.
  - E11 and E14 differ in budget (150k vs 1M) and in the v2.1 values, so this run does not attribute the gain.
- **Learning curve, last 25%** (OLS slope, alive frames per 100k decisions):

  | Arm | 48800 | 48900 | 49000 |
  |---|---:|---:|---:|
  | core | −7 | −151 | +112 |
  | shared | −126 | −269 | +413 |

  Neither arm shows a consistent upward trend at the end.
- **Critic and policy** (mean of the last 10 rollouts):

  | Arm | Explained variance | Movement entropy |
  |---|---|---|
  | core | 0.52 / 0.52 / 0.62 | 1.87 / 2.04 / 1.95 |
  | shared | 0.70 / 0.65 / 0.69 | 2.12 / 1.98 / 1.86 |

  Separate critics did not fit better than the shared trunk.
- **Shaping share** is 0.054–0.060 (target about 5%; well below the 25% flag).
- **Behavioural diversity.** 0 identical per-seed outcomes between any two training seeds in either arm, so there is no E11-style collapse.

## Run

- **Candidates.** 6 (2 arms × 3 seeds), each with 1,000,000 training decisions on game seeds 47000+. Evaluation was deterministic, masked, with no skills, on 8 dev seeds per candidate.
- **Jobs.** 54, all rc 0, none skipped. Training took 1,742–2,052 s per job, 2 in parallel, with 1 torch thread per process. The whole run took about 1 h 55 min.
- **Decisions.**
  - **Per candidate:** 1,013,247 to 1,029,814, under the 1.2M cap.
  - **Total:** 6,114,422.
  - **Engineering check (before preregistration):** 4,096 decisions (2 × 2,048 training smokes on game seeds 47900+).
- **Library and environment.** Library sha256 `b4319509…`; torch 2.9.1 (provenance.json).

## Caveats

- **Two changes at once.** The core arm changes the trunk split and adds observation normalisation together, so the result does not separate their effects.
- **Seed spread.** Candidates vary widely: core 48900 is the best of the 6 at 3,527, yet core loses on the other two seeds. Three seeds cannot settle a single-factor question at this variance.
- **The normaliser starts late.** It is updated after each rollout's PPO update, so the first rollout is unnormalised.
- **Checkpoints are not promoted.** No `model.pt` here is promoted.

## Reproduce

`python research/rsi/e14_ppo_core.py recompute research/rsi/evidence/e14_ppo_core_20261129` reproduces `result.json`. `SHA256SUMS` lists every file.
