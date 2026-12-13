# M127 — graze margin for linear projectiles in the combined fork (lane A)

Brief: `claude/taisei-rsi-worker-brief-20261214.md` §2 (supervisor dispatch Cycle 90, 2026-12-14 ~04:50 SGT; lane A).
H127: a small extra radius applied only to FD-extrapolated linear projectiles in the comb fork's contact test converts
grazes into predicted hits without the alarm cost of a global margin (fd2_m1 global +1: 4.7 %).

## Step 0 declaration (committed before any step-0 metric)

- New opt-in module `research/rsi/tti_fork_margin.py` (pure, observation-only; AST no-oracle test; identity with
  `tti_fork_comb` at margin 0 tested): the fork2 part of the combined fork (fd2_m0) gets semi-axes + m on projectiles
  that are FD-extrapolated (seen at f − 1) AND linear (FD1, or |second difference| ≤ 2/55 px/frame² = M118's 2 px over
  10 frames); everything else (tele_r6 part, lasers, projectiles without history) unchanged; union = the pinned
  `tti_fork_comb.combine`. Pins never edited: tti_fork_comb 6711c4e3…, tti_fork_tele 93599bb2…, tti_fork2 3e2597d1….
  Tests `test_tti_fork_margin.py` (11).
- Script `research/rsi/m127_step0.py` (+ `test_m127_step0.py`, 8 tests); `step0/declaration.json` (script and module
  sha256, samples, rules, cost):
  - members margin ∈ {0.5, 1.0, 1.5} px (+ v1, comb reported);
  - GUARD = M121's step-0 guard set (24 spent val BOMB episodes M100 s3e 125000–125003 + M98 s1h 135000–135003 × 3
    lineages; M121: 315,921 alive decisions); new-alarm rate = played action predicted hit within 30 where v1 has none;
  - gated DEATHS = the 21 M124 U-linear life losses (M124 `per_life_loss.jsonl.gz`, primary, class U,
    projectile/linear; 16 M121 CP1 ARM S6E episodes); report = the other 49 M124 primary life losses;
  - coverage = member predicts a hit within 30 for the played action held at j0 = k − 5;
  - **rule (brief): select the largest margin with new-alarm ≤ 3.0 %; gate: its coverage ≥ 0.30 → PASS; else (or no
    eligible member) M127 FALSIFIED at step 0;**
  - fidelity per episode (fail closed): pre-alive, v1 == observation TTI, logged shield row reproduced (guard: v1;
    death episodes: comb), comb blind at j0 within 59 on every gated death (M124's U).
  - Declared cost 876,861 re-simulation decisions ≤ 1,200,000.
- Plumbing smoke before the declaration, outside every sample (`smoke/`): M121 CP1 ARM S5E 48500 / 146005 (first life
  loss; comb row check at 628 decisions) and M100 s3e 48500 / 125004 (guard kind); both pass; 24,296 decisions.
  Local library a7df634e… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim PASS),
  torch 2.9.1+cu128 CPU, Python 3.13.18.

## Step 0 result — **M127 FALSIFIED at step 0** (`step0/selection.json`, `step0/deaths.json`, `step0/child/`)

Declaration committed @ 643a2b53 before any metric. Run 04:55–06:00 SGT, local 2 cores, one episode per process;
48/48 episodes rc 0, **0 skipped** (every fidelity check passed: pre-alive, v1 == observation TTI, logged shield rows
reproduced by v1 on the guard logs and by **comb** on the 24 M121 CP1 ARM S6E logs); **876,837** re-simulation
decisions (declared 876,861 = a 1-decision upper bound per guard episode: each guard child stops at its last trace row
without stepping it, 24 episodes).

Identity checks: comb's guard new-alarm rate **2.1126 %** (6,674 / 315,921) = M121's committed step 0 exactly; comb
predicts no hit within 59 at k − 5 for the played action on all 21 gated deaths (M124's U classification reproduced).

| member | new-alarm rate vs v1 (guard, 315,921 alive decisions) | vs comb | S1H / S3E | coverage at k − 5 of the 21 M124 U-linear deaths (within 30) | within 59 |
|---|---|---|---|---|---|
| v1 | 0 | – | 0 / 0 | 0 | 0 |
| comb (M121 ARM) | 2.11 % | – | 1.86 / 2.33 % | 0 | 0 |
| margin 0.5 px | **3.80 %** ✘ | 1.68 % | 3.59 / 3.97 % | **0.524** (11/21) | 0.571 |
| margin 1.0 px | 5.37 % ✘ | 3.26 % | 5.20 / 5.52 % | 0.667 | 0.714 |
| margin 1.5 px | 6.77 % ✘ | 4.66 % | 6.71 / 6.82 % | 0.714 | 0.810 |

**No member has a new-alarm rate ≤ 3.0 %** → no eligible margin → **FALSIFIED at step 0** (the declared rule; final).
No checks, no preregistration, no CP1 / CP2 episode.

Report only:
- The margin does see the grazes: 0.5 px already predicts 11 of the 21 U-linear deaths 5 decisions ahead (per lineage
  48500 0.33, 48600 0.63, 48700 0.57); coverage at k − 1 0.86. But it alarms on 1.7 % more alive guard decisions than
  comb, on both guard stages (S1H and S3E alike), i.e. the alarm cost is not stage-specific.
- 82 % of the guard's projectile rows are FD-linear (40.45M of 49.35M), so "linear only" barely narrows the margin
  versus a global one: +0.5 px on linear projectiles costs 1.7 points, close to fd2_m1's global +1 px (+3.5 points
  over fd2_m0).
- All 70 M124 life losses at k − 5 (within 30): comb 0.114, margin 0.5 / 1.0 / 1.5 = 0.286 / 0.371 / 0.429; by M124
  class U 0 → 0.34 / 0.44 / 0.47, E-sel 0.10 → 0.10 / 0.40 / 0.60, T 0.5 (unchanged), B 0; by killer linear
  projectiles 0.03 → 0.45 / 0.66 / 0.76, lasers and nonlinear projectiles unchanged (as designed).
- The run-25 auditor note (tele `telegraph_hit_mask` exact-collinear crossings) is untouched here (tele part = comb's
  by construction); it cannot explain the margin members' extra alarms, which come only from the fork2 part.
