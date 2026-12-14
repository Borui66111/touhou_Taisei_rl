# M11 / E11 — PPO v1 vs PPO v2 from scratch (brief 2026-11-29-d)

Preregistration **T-20261128-82**; result **T-20261128-83**. Rebuilt simulator (public Taisei 5668c41b + patch),
libtaisei_sim sha256 `90cf8121…`, torch 2.9.1. Stage 1 Easy, 150k training decisions per candidate,
training game seeds 47000+, deterministic evaluation on dev seeds 42152–42159, skills NONE.
Reproduce: `python research/rsi/e11_ppo_v1_vs_v2.py recompute <this dir>`.

## Verdict: **INDETERMINATE** (preregistered rule)
Mean of v2 means 1583.3 vs v1 1379.4 = **1.148×** (between 1.1 and 1.5); v2 wins 2/3 seeds;
**all three v2 candidates FAIL the FREEZE gate**; fatal outward-wall commands 0/0/0.

| training seed | v1 mean alive | v2 mean alive | paired v2−v1 (8 seeds) |
|---|---|---|---|
| 48800 | 1074.9 | 1595.4 | +617 +418 +212 +475 +509 +584 +773 +576 |
| 48900 | 1988.5 | 1559.2 | −305 −408 −160 −458 −643 −403 −803 −254 |
| 49000 | 1074.9 | 1595.1 | +635 +312 +327 +589 +566 +602 +536 +595 |

Every episode of every candidate is a 3-death game over (0 clears, 0 timeouts, 0 Bombs).
Divergence step v1 vs v2 (F2) = 0 on every seed (different policies from the first decision).
References (committed arrays, 42152–42159, no new runs): heuristic 1654.8, E1-repro control 1023.8,
E8 child-48600 5909.4 (T-73), teacher 6978.1.

## Mechanism (freeze check + audit v2, 8 episodes per candidate)
| candidate | stay | shadow stay | unjustified stay | jitter | max streak (threat) | outward cmd | pinned | fatal outward | FREEZE |
|---|---|---|---|---|---|---|---|---|---|
| v1_48800 | 0.000 | 0.013 | 0.000 | 0.000 | 38 | 0.987 | 0.926 | 24/24 | PASS |
| v1_48900 | 0.000 | 0.004 | 0.000 | 0.000 | 39 | 0.991 | 0.899 | 24/24 | PASS |
| v1_49000 | 0.000 | 0.013 | 0.000 | 0.000 | 30 | 0.987 | 0.926 | 24/24 | PASS |
| v2_48800 | 0.077 | 0.046 | 0.057 | 0.592 | 49 | 0.000 | 0.000 | 0/24 | FAIL |
| v2_48900 | 0.117 | 0.043 | 0.117 | 0.397 | 25 | 0.000 | 0.000 | 0/24 | FAIL |
| v2_49000 | 0.544 | 0.012 | 0.530 | 0.278 | 60 | 0.000 | 0.000 | 0/24 | FAIL (also stay excess 0.53) |

* v1 collapses to wall-pinning: ~99% of vulnerable decisions command into a wall, every death is a fatal
  outward command, and seeds 48800 and 49000 converge to the identical deterministic behaviour (same per-seed
  alive frames). It passes the freeze gate only because it never stays.
* v2 removes wall-pushing completely (mask) but replaces it with dithering (direction reversals on 28–59% of
  consecutive decisions) and unjustified stays (6–53%, gate 2%). v2_49000 sits still half the time.
* Shaping share of |reward| in training: 0.023% / 0.026% / 0.024% (inert at w = 1, as flagged in T-81). The active
  v2 terms are survival (~136k), death (~−61k) and stay (−2.4k to −4.6k frame-units).
* Critic explained variance (mean of the last 10 updates): v1 0.73 / 0.73 / 0.91; v2 0.91 / 0.76 / 0.90.
  The critic is fitting; v2's weakness is not a value-scale failure.
* Training curves (`training.curve_mean_finished_episode_alive_frames` in result.json): noisy, ~1.2k–3.3k, no
  clear upward trend in 150k decisions for either arm.

## Decisions and jobs
Per candidate 160,199 / 167,508 / 160,199 (v1) and 164,363 / 164,074 / 164,361 (v2), all ≤ 250k.
54 jobs, all rc 0, no budget skip; longest job 243 s (v2 training); whole run ~24 min.
