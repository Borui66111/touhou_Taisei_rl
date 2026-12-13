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
