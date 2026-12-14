# M134 — stage-scoped moving-laser hazard (S5/S6 only) in the combined fork (lane B)

Brief `claude/taisei-rsi-worker-brief-20261214-e.md`, lane B (supervisor Cycle 94). LONG, run 1 of ≤ 2.

**H134:** adding `tti_fork_lasermo` moving-laser hazards to the combined fork **only on Stages 5 and 6** raises
Stage 5 Easy survival and clears of the M121 ARM stack, with Stage 6 Easy held.

## 1. Step-0 declaration (committed before any step-0 metric on the declared sample)

- Script `research/rsi/m134_step0.py` (+ `test_m134_step0.py`), a thin rebinding of the pinned `m129_step0.py`
  (d8b03026…, unchanged: `frames_for`, `row_ok`, `within`, M128 R1 set, `coverage_block`, `select`); rebound constants
  only: members lm_fd1_m0 / lm_fd1_m1, increment line 2.5 points, coverage gate 0.50. Its child is m129_step0's comb-row
  'deaths' child extended to the full trace with the M134 guard accounting (re-stated; disclosed).
- `step0/declaration.json`: members, GUARD_S56 sample (48 spent M121 CP1 ARM val episodes, S5E 146000–146007 + S6E
  146100–146107 × 48500 / 48600 / 48700), exclusion = decisions k − 60 … k of every life loss k (trace pre-alive 1,
  post-alive 0), gated deaths = M128's 35 R1 life losses (k − 5 coverage), rule, exact cost.
- **Rule (brief, verbatim):** select the member with the highest coverage at k − 5 of M128's 35 R1 deaths whose
  increment (share of GUARD_S56 decisions where member+comb predicts a hit within 30 for the played action and comb does
  not) ≤ 2.5 points; ties → lower increment. Gate: selected coverage ≥ 0.50. No eligible member → **FALSIFIED at step
  0** (final).
- **Budget (disclosed, written reason):** the brief's step-0 line is ≤ 0.6M, but the briefed GUARD_S56 sample costs
  exactly its committed trace lengths, **944,166 decisions** (S5E 376,279 + S6E 567,887). The guard set is fixed by the
  brief and cannot be cut without changing the criterion; the whole M134 projection (step 0 0.94M + checks ≤ 0.25M +
  CP1 ≈ 1.9M + CP2 ≈ 1.0M + replays ≤ 0.06M ≈ 4.2M) stays inside the 4.5M task budget. Declared line 960,000.
- Plumbing smoke (outside the sample; computed before the declaration): `smoke/` = M126 CP1 ARM1 (= M121 ARM exactly)
  S5E 48500 / 162005: re-simulated 6,708 decisions, comb shield rows reproduced at every checked decision, v1 == the
  policy's TTI, pass.

## 2. Step-0 result — **H134 FALSIFIED at step 0 (final)**

Run 2026-12-14 00:49–01:52 UTC, local 2 cores, pinned `m134_step0.py` (sha 1166a1d2… = the declaration), one
episode per process. **48/48 episodes passed every fidelity check, 0 skipped**: pre-alive == native alive at every step;
v1 == the policy's TTI and the logged comb shield row reproduced by `tti_fork_comb` at every checked decision; every
M128 k is a fatal decision of its trace (S5E fatal decisions == M128's 67 exactly; S6E 70 == M124's count).
**944,118 re-simulation decisions** (+ smoke 6,708).

GUARD_S56: 935,223 alive decisions, 8,357 excluded (k − 60 … k of 137 life losses) → **926,866 guard decisions**
(S5E 367,925; S6E 558,941); a moving laser is present on 118,725 of them (12.8 %).

| member | increment vs comb (all) | S5E | S6E | new vs v1 | coverage k − 5 (35 R1 deaths) |
|---|---|---|---|---|---|
| comb | — | — | — | 0.67 % (S5E 0.46, S6E 0.81) | 0.143 |
| lm_fd1_m0 | **3.63 %** ✘ | 2.57 % | 4.33 % | 4.31 % | 0.800 |
| lm_fd1_m1 | **3.78 %** ✘ | 2.77 % | 4.45 % | 4.45 % | 0.857 |

- **No member has an increment ≤ 2.5 points → FALSIFIED at step 0 (declared rule; final).** Even restricted to S5E
  (report only) both members exceed the line.
- Coverage reproduces M129's committed step-0 values exactly (comb 0.143, fd1_m0 0.800, fd1_m1 0.857), so the
  perception side is unchanged: FD1 sees 28–30 of the 35 moving-laser killers five decisions ahead.
- Per lineage coverage (fd1_m1): 48500 0.79, 48600 0.89, 48700 0.92.
- Reading (brief fallback): **moving-laser hazards are retired for the shield.** On the very stages where they kill,
  the FD1 laser hazard raises a hit-within-30 alarm on ≈ 3.6 % of alive decisions that comb does not — 5× comb's own
  S5/S6 alarm cost over v1 (0.67 %). The S5 frontier lever list is now empty of perception fixes.

Files: `step0/selection.json` (all rates, per stage, coverage blocks), `step0/deaths.json`, `step0/child/` (48 per-episode
records). The driver `m134_scoped_lasermo.py` (+ 11 tests; thin wrapper over pinned m129_laser_motion.py with the stage
scope) is committed for the record; **it ran no episode** (no checks, no prereg, no CP1/CP2); no 165xxx seed was played.
