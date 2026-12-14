# M48 — velocity-export audit, Stages 1–3 (brief 2026-11-30-f, lane B)

Preregistration: ledger T-20261128-152 (commit 15fb005). Result: T-20261128-153.
Driver: `research/rsi/m48_velocity_audit.py` (`recompute` reproduces `result.json` from the logs).

Policy: v3-m3 teacher (M37 episode child path), deterministic, unmasked, skills NONE, Reimu A, Easy.
Training seeds only: Stage 1 47910 (20k cap), Stage 2 47911 (10k), Stage 3 47912 + 47900 (10k).
Pair = same collision-active enemy bullet (PROJECTILE_ENEMY, no PFLAG_NOCOLLISION) at t and t+1 with
contiguous frames; inconsistent := |(pos[t+1] − pos[t]) − v_exported[t]| > 0.5 px.

## Verdicts (preregistered rule on (c): ≥ 1% MATERIAL, < 0.1% NEGLIGIBLE)

| Stage | vulnerable decisions | (c) with inconsistent bullet ≤ 48 px | verdict |
|---|---|---|---|
| 1 (47910, won, 0 deaths) | 13,031 | 0 (0.000%) | **NEGLIGIBLE** |
| 2 (47911, 3 deaths) | 9,480 | 0 (0.000%) | **NEGLIGIBLE** |
| 3 (47912 + 47900, pooled) | 3,933 | 416 (10.58%) | **MATERIAL** |

## (a)/(b) inconsistent share of pairs

- Stage 1: 0 / 677,243 pairs (PFLAG_NOMOVE pairs 14,640, all consistent: stationary crystals).
- Stage 2: 5,656 / 758,828 = 0.75%, **none with PFLAG_NOMOVE** (0 NOMOVE pairs); top-64 2,512 / 401,515;
  within 48 px 0 / 4,577.
- Stage 3: 230,935 / 862,699 = 26.8%; NOMOVE 230,935 / 231,048 = 99.95%; without NOMOVE 0 / 631,651.
  Top-64: 51,009 / 273,639 (all NOMOVE); within 48 px: 4,162 / 7,773 = 53.5% (all NOMOVE).

## (d) residuals of inconsistent pairs (max over k ≤ 14)

- Stage 3, all inconsistent (NOMOVE): exported velocity median ≫ 3 px; finite-difference v_fd = pos[t] − pos[t−1]
  leaves 83,544 / 230,935 > 3 px (far bullets on the curved trail). Hitting class 7×7 / 0x4100: 64,474 pairs,
  v_fd > 3 px at k ≤ 14 on 25.0% (median 0.99 px, p90 12.1 px, max 197 px).
- **Post hoc, report only:** within 48 px of the player (the collision-relevant subset) v_fd residual at k ≤ 14 is
  median 0.19 / p90 0.37 / max 0.80 px, 0 / 4,162 > 3 px (k ≤ 30: max 2.19 px); exported velocity: median 42.1 px.
  pos − previous_position (FFI) = v_fd on 229,309 / 229,309 checked pairs.

## (e) second mechanism (inconsistent without PFLAG_NOMOVE)

Stage 2 only: 5,656 pairs, flags 0x10 (PFLAG_NOCLEAR), 12.6×12.6, all in the stage boss segment, phase_index 1;
error up to 18.2 px; never within 48 px of the player (0/5,656); 2,512 in the observation's top 64.
Finite-difference velocity does not fix these (v_fd > 3 px at k ≤ 14 on 5,471 / 5,656). Source not traced.

## Validity / budget

Pipeline check before prereg: 47900 (1,500-frame cap) = M45's committed rollout, 1,500/1,500 moves, digests,
alive flags. The full 47900 run matches the same prefix again. Obs top-64 selection checked bit for bit
every decision (fail closed). Decisions: 1,500 + 13,031 + 9,979 + 2,742 + 2,189 = **29,441** (hard stop 60,000).
Files: `pipecheck/` (+ SHA256SUMS.prereg), `episodes/s<stage>_<seed>.{frames,incons}.jsonl.gz` + report/meta/log,
`jobs.json`, `result.json`, `SHA256SUMS`. Library sha256 eb9b6ae5…, torch 2.9.1 CPU.
