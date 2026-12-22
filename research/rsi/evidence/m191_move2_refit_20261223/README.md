# M191 — MOVE-2: one more on-policy refit round of M182's recipe, from MOVE (LONG, lane B)

Brief `claude/taisei-rsi-worker-brief-20261223.md`, lane B 4 (supervisor Cycle 153). Preregistration: ledger event "M191 preregistration" (`task` M191).

**H191.** MOVE still fails late in Stages 5–6, partly to lasers; refitting it on its own games (the states it now visits) with the same moving-laser safe-set loss cuts those failures further — the DAgger step of the M169 → M182 loop.

## Design

- **Base:** MOVE per lineage = M182's committed fits `fanout/results/m182-fit-20261221/fit-<p>/fit/m182_move_of_<p>.pt` (630 inputs, its own `add_in`), shas 4e40d0b1… (48500), 7bcfadd6… (48600), 89ac602c… (48700) = M182's G1 record = the runner manifest.
- **Data (`m191-data`, runner, one job per lineage):** 90 greedy games of MOVE alone to their natural end, training seeds 200620–200649 (48500), 200650–200679 (48600), 200680–200709 (48700); each lineage 5 S5E, 8 S5N, 5 S5H (cap 30,000), 8 S6E, 4 S6N (40,000); every fourth game of a row held out (index 3, 7) — M182's mix and split. Child = M182 CP1's MOVE child + M182's read-only recorder; the recorder keeps the 612 base inputs (checked again by M182's open-loop feature replay in the fit job) and checks per decision that the 18 appended inputs equal encoded(Final's frames) (`<seed>.m191.json`).
- **G0 (before any fit):** M182's definitions (T-20261128-611 / T-613) with MOVE as the model. PASS iff p_hit ≥ 0.40 AND (p_hit − p_base)/(1 − p_base) ≥ 0.40, lineages pooled; else H191 FALSIFIED at G0, no fit. Report: Bomb presses in the 30 alive decisions before a hit.
- **Fit (`m191-fit`, only after an "M191 G0" PASS event):** M182's MOVE fit unchanged in its constants (label loss + 1.0 × moving-laser safe-set loss, 18,816 updates, lr 1e-4, clip 0.5, streams [p, 182, 0] / [p, 182, 1]) from MOVE's weights with a **fresh Adam** (M182's fit files carry no optimizer state). One arm. No loss on the skill head (as M182); its change is recorded.
- **G1 (read once, held-out games pooled):** PASS iff unsafe(MOVE-2) ≤ 0.75 × unsafe(MOVE) on counting decisions from decision 10,000 on AND ≤ 1.05 × before it; a miss = FALSIFIED at the gate.
- **CP1 (`m191_cp1_eval.py`, committed before G1 is read):** MOVE-2 v MOVE alone, both played: S4L 200710–200725 (20,000), S5N 200726–200741, S5H 200742–200757 (30,000), S6E 200758–200773 (40,000), 3 lineages → 192 pairs. SUPPORTED iff D ≥ +15 of 192 AND R ≥ 1.04 AND no lineage < MOVE − 3 AND every clear genuine AND the lowest-seed MOVE-2 clear of each row replays equal. FALSIFIED iff D ≤ +2 or R < 1.00. Else INDETERMINATE. Mechanism (report): hits per 1,000 alive (lasers separately), Bombs before any hit, death-bombs, lives lost; hits + pre-hit Bombs per 1,000 alive (better dodging SHOWN only if it falls by ≥ 10 %).
- **Budget:** soft 10M, hard 12M in all (data + the fit jobs' replays + CP1 + step 0s + replays). Checkpoints G0, G1, CP1.

## Files

- `m191_move2_refit.py` (thin wrapper over the pinned `m182_late_refit.py` 3420495a…), `test_m191_move2_refit.py`.
- `checks/` — step 0: `identity.json` (M182 CP1's committed MOVE game S5H 48600 / 182712 through M191's data child), `checks.json` (M182's smoke on S5N 48600 / 187740), `step0.json` (gates, seed scan, pass).
- `recount/raw_recount.py` — stdlib + numpy recount of G0, G1 and CP1 from the raw files, committed before the first data game.

## Results

- **Step 0 PASS** (36,692 decisions, local Intel, pinned math env, torch 2.9.1): identity = M182 CP1's committed MOVE game S5H 48600 / 182712 through M191's data child, every field but `task` and every tti row equal, appended inputs exact on all 7,596 decisions; pipeline S5N 48600 / 187740 (14,548 decisions): feature replay digest / record / array equal, observer's old times equal, swept inputs 14,549 / 14,549 independently checked (0 mismatches), appended inputs exact; seeds free (one ledger number 200704 in T-20261128-158 = M30's `lc_steps[1]`, excused exactly). Preregistered: T-20261128-635.
- **G0 PASS** (T-20261128-639; data run 51131724710, 90 games, 1,704,515 decisions, 38 clears, rc 0 × 3, nothing cut): 196 hits from decision 10,000 on, p_hit 0.6531 (128), p_base 0.2195 (26,118 blocks), corrected 0.5555 (bars 0.40 / 0.40); by lineage corrected 0.434 / 0.577 / 0.645; static times p_hit 0.4133, corrected 0.3577; late hits by killer: laser 109, projectile_end 66, projectile_swept_only 19, body 2. Raw recount (`recount/g0_raw_recount.json`) equal. Report: no Bomb press in the 30 alive decisions before any late hit (a Bomb's invulnerability outlasts the window), 665 presses over 1,689,292 alive decisions. `DATASET_CARD.json` written.
