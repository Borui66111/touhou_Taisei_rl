# M188 — MOVE-K: one network with MOVE's moves and LATE-251's Bombs (lane B)

Brief `claude/taisei-rsi-worker-brief-20261222-d.md`, lane B 3 (supervisor Cycle 151; design = brief 20261222-c lane B 4 with rulings (a) and (b)).
New training method, so the fit is audited DEEP before the result counts.

**H188.** M182's refit plus a distillation loss that keeps LATE-251's Bomb decisions gives one network (MOVE-K) that clears more than MOVE alone (and about as many as HYB-M).

## Fit (`m188_skill_kl.py m188-fit`, job `m188-fit-20261222`, one job per lineage)
- M182's MOVE fit exactly (pinned `m182_late_refit.py` 3420495a: base LATE-251 of the lineage, M182's committed data games 187610–187699 and fit / held-out split, open-loop replay,
  the 18 moving-laser inputs + add_in = 0, label loss, safe-set loss, 18,816 updates, lr 1e-4, clip 0.5, restored Adam, streams [p, 182, 0/1]) **plus one term:**
  λ · KL(LATE-251 ‖ student) of the skill head, **λ = 1.0**, teacher frozen (its skill logits on its own 612 inputs, computed once before the first update).
- **Ruling (b):** 64 uniform fit rows per update (alive and dead), unmasked 3-way skill softmax, third stream [p, 188, 2].
- Disclosed side effect: M182's fit gave the skill head no gradient (Adam skipped it); with the term, Adam also moves it by its restored moments.
- In-job identity (fail closed): one update each with λ 1, λ 0 (term present) and no term (= M182): λ 1 v λ 0 every parameter within 1e-6 and first KL ≤ 1e-8;
  λ 1 v no term every parameter outside `skill_actor.*` within 1e-6 (the skill head's difference recorded).
- Job stop = the lineage's committed data-game decisions (569,147 / 563,376 / 557,517; 1,690,040 in all). No new game data (`DATASET_CARD.json`).

## G0 (`m188_skill_kl.py g0`, offline, read once, M182's held-out games)
- (i) skill argmax agreement with LATE-251 on held-out **alive** rows ≥ 0.98 AND mean |ΔP(Bomb)| ≤ 0.02 (lineages pooled; per lineage and dead rows reported).
- (ii) **Ruling (a):** per lineage keep = (1 − ratio_K) / (1 − ratio_MOVE) ≥ 0.90, ratio = unsafe(model) / unsafe(LATE-251) on counting decisions ≥ 10,000 (M182's G1 code),
  ratio_MOVE = M182's committed G1 values 0.4155 / 0.3280 / 0.3200 (48500 / 48600 / 48700).
- PASS iff (i) and (ii) for all three lineages; a miss = H188 FALSIFIED at G0.

## CP1 (`m188_cp1_eval.py`, after G0 PASS and M187's committed result)
- MOVE-K alone, played by M185's hybrid child with both roles = MOVE-K (as M187 played MOVE), on M187's panel: S4L 190620–190635 (20k), S5N 190636–190651, S5H 190652–190667 (30k),
  S6E 190668–190683 (40k); 16 seeds × 3 lineages = 192 games. Comparators = **M187's committed MOVE and HYB-M games** (sha-checked against M187's manifest; never played again).
- **SUPPORTED** iff D(MOVE-K − MOVE) ≥ +18 of 192 AND R ≥ 1.04 AND no lineage < MOVE − 3 AND every MOVE-K clear genuine AND the lowest-seed MOVE-K clear of each row replays equal.
  **FALSIFIED** iff D ≤ +2 or R < 1.00. Else INDETERMINATE. Report v HYB-M: "matches HYB-M" iff D ≥ −6.
- Step 0 (≤ 100,000, Intel): model gates; identity = the child with both roles = MOVE reproduces M182's committed MOVE S5H 48600 / 182712; pipeline MOVE-K S4L 48600 / 200600
  (independent swept inputs, digest-equal replay); seed scan of 200600–200619.
- 8 shards (`m188-cp1-20261222`, folders `cp2-s0…s7`, 6 games of each row each), stop = min(own worst case 720,360, equal share); cut games → `m188-rest`, else INCOMPLETE.
- Raw recount: `recount/cp1_raw_recount.py` (stdlib only), committed before any game.

## Budget
Soft 7M, hard 8M in all: fit replays 1,690,040 + CP1 step 0 ≤ 100,000 + 192 games (≈ 3.4M expected from MOVE's committed lengths) + replays ≤ 120,060.

## Status
- Preregistered T-20261128-630. Fits: job `m188-fit-20261222` (run 51039001182), rc 0 × 3; identity λ 1 v λ 0 and v no term (outside `skill_actor`) within 1.5e-8, first KL 0.
- **G0 PASS** (`g0.json`): (i) alive agreement 0.9986 (407,755 / 408,345), mean |ΔP(Bomb)| 0.0017; (ii) keep 48500 0.987, 48600 0.998, 48700 0.993.
- Post hoc (`report/bomb_rows.json`, decides nothing): rows preferring a Bomb on held-out alive rows, LATE-251 / MOVE / MOVE-K: 48500 699 / 1,629 / 742, 48600 408 / 3,058 / 378, 48700 722 / 2,007 / 759; MOVE alone already agreed 0.98–0.99 with LATE-251, so the agreement bar is weak by itself.
- **CP1 step 0 PASS** (`cp1/checks/checks.json`, 39,080 decisions, local Intel): identity (both roles = MOVE) = M182's committed MOVE S5H 48600 / 182712 on every committed record; MOVE-K pipeline S4L 48600 / 200600 cleared, swept 15,743 / 15,743, replay digest-equal; MOVE-K gates (`cp1/checks/m188_models.json`) pass; seeds 200600–200619 free. Shard stops at used 1,729,120: 720,360 each (own worst case; total if all stop 7,612,060 ≤ 8M).
- CP1 shards: not launched — they wait for M187's committed result (lane A; all 24 M187 shards are in).

- **CP1 → H188 SUPPORTED (T-20261128-640; review_required):** MOVE-K 121 v M187's MOVE 82 of 192 (D +39, bar +18; R 1.1426, bar 1.04), lineages +16 / +23 / 0, rows S4L 48 v 36, S5N 46 v 34, S5H 11 v 8, S6E 16 v 4; every MOVE-K clear genuine, 4 / 4 replays equal, recompute equal, raw recount (`recount/cp1_raw_recount.json`) equal. Report: v HYB-M 121 v 129 (D −8, R 0.962) → does not match HYB-M (bar −6); S6E 16 v 4 v 15. Decisions: M188 total 5,374,863 (hard 8M).
