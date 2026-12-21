# M180 — labels that see moving lasers (lane A, LONG, run 1 of ≤ 5)

Brief `claude/taisei-rsi-worker-brief-20261221.md`, lane A 3 (supervisor Cycle 139). Training driver `research/rsi/m180_moving_labels.py`, CP1 driver `m180_cp1_eval.py`, tests
`test_m180_*.py`, separate CP1 recount `recount/cp1_raw_recount.py` (all written before any training phase and before any CP1 game of M179 or M180).

**H180.** With M179's longer training caps, M175's inputs AND the safe set + shield label computed from the same moving-laser hit times, the policy alone is hit less by lasers and
clears more than SAFE-215.

## Design (fixed before any training phase)

- **Thin wrapper** over lane B's pinned M175 driver (dcd3888f); no pinned file is edited or copied. Start SAFE-215 + its Adam, indices 216..251, three lineages, M175's 18 appended
  inputs (x[612:630], zero-initialised `add_in`), own moves, L_safe 1.0, skip layer: M175's recipe.
- **Difference 1, caps (= M179's):** S4 20,000 · S5 30,000 · S6 40,000; S2 / S3 10,000. A phase is 25,088 decisions and starts with a fresh episode, so no training episode is
  longer than that (as M179 discloses).
- **Difference 2, hit times:** the safe-move set S of L_safe and the shield that labels the rollouts read x[612:630] (the final stack's hit times: combined fork, SWEPT + BODY, moving
  lasers) in place of x[552:570] (swept projectiles, static lasers). Both are module names read at call time (`m168.TTI`, `tti_shield.TTI_OFFSET`), so **the label path took them
  without editing a pinned file** and both parts of the brief's change are made.
- **Disclosed side effect:** M98's proactive Bomb trigger reads the same shield row, so its Bombs (and their skill labels) also follow the final stack's hit times, as in the final stack
  itself. The skip layer's input stays x[552:570].
- **Records** per phase: M175's (inputs175), M169's (own, safe, skip, db, swept) with the shield-row check asked about the new frames, and `m180/phase<j>.json` (cap, decisions and hits
  before / from frame 10,000 with killers). A failed record stops the chain.
- **Segments:** 1 = 216..233, 2 = 234..251 through M175's continuation path (`m175_continue.py`, pinned, under this driver's names).
- **Rollout seeds** 173288–173887 (200 per lineage, counter from 0); pipelines 175490–175498. Scan (`seed_scan.json`): free. CP1 plays M179's 182632–182679 on purpose.

## Step 0

**PASS, 632,934 of 700,000 decisions** (local, Intel Xeon @ 2.10 GHz, lineage 48600, math env as always; torch 2.9.1).

| Part | Result |
|---|---|
| (a) window 208..215 | 8 of 8 digest-equal at the recipe's caps |
| (a) old hit times put back (`--hits old`) | the plumbing phase 216 (S3 Hard, 25,088) = **M175's committed one on all 15 comparisons** (steps, labels, skill rows, every record incl. inputs175, every update statistic) |
| (a) new hit times, S3 Hard | every record holds: S = the shield's own decoder on all 200,000 buffer rows and 25,088 phase rows, label = the shield's move on every override; 2,826 shield rows read another value than with the old hit times; first other shield row at decision 273, first other drawn move at 569. Overrides 54.0 v 35.6 per 1,000, drawn unsafe share 6.7 v 4.7 %, L_safe 0.154 v 0.057, hits 11 v 11 (none by a laser v 2) |
| (a) new hit times, S6 Easy at the 40,000 cap | one episode of 25,088 decisions, 15,088 past frame 10,000, every record holds there; hits 1 before / 4 after (2 lasers) |
| (b) **gate: late laser hits announced** | **new 19 of 19 (bar ≥ 50 %), old 10 of 19**; at the true frame within 3: 18 v 10; moving-laser term alone 11. Stage 5: 11 v 2 of 11; Stage 6: 8 v 8 of 8 |
| (c) cost (two at a time on 2 CPUs) | 1,418 s and 1,621 s (S3H), 1,084 s (S6E) per phase; the hit times take 41 % of it |

- **(b) in detail** (`checks/announced.json`, `checks/announced/`). Games: per lineage the committed M177 game with the most late laser hits, then the best remaining one (48500 / 173090,
  48600 / 173024, 48700 / 173048, 48500 / 173042); the rule reads the committed killer records only and was fixed before any announcement was computed. They hold 19 of M177's 130 late
  laser hits. Replayed open loop, every stage start and end equal to the committed state. "Announced" = the move played was outside S (predicted hit within 30 frames) at one of the last
  30 decisions at least. The hit times were computed from 330 decisions before each hit on (their histories hold the last few frames only).
- **What the gate does not show:** there is no base rate for moves that were not hit, and in several Stage 5 cases the new hit times read "1 frame" for most of the 30 decisions before the
  hit, i.e. the player stood inside an announced (telegraphed) laser for a while. The signal exists; how specific it is was not measured. On Stage 6 the old hit times also announce all
  8, but later (typically 1–5 unsafe decisions against 13–30).
- **Record note:** `checks/checks.json` carries `driver_sha256` dd48799c…, which is M149's file: M149's pinned `prepare` writes its own sha over mine. The driver of every step-0 process was
  `m180_moving_labels.py` 350b359e… (recorded in `checks/announced.json`; the file was not changed between the start of step 0 and this commit).
- **Dry run of both runner paths** with stubbed phases (no simulator): segment 1 ends in `resume_model_phase233.pt` (its runner record names it `cp1_…`, the pinned loop's own word); the
  continuation resumes at 234 from it, rebuilds 226..233 from the chain, copies its records, and refuses a window phase replayed at a wrong cap.

## Criteria (preregistered in the ledger, `M180 preregistration`)

- **S1** (after segment 1) and **CP0** (after segment 2): integrity only, as M179's checkpoint 0. **CP1:** M179 CP1's rows, seeds and bars against SAFE-215: SUPPORTED iff D ≥ +14 of
  144 AND R ≥ 1.04 AND no lineage < REF − 3 AND all clears genuine AND the lowest-seed clears replay equal; FALSIFIED iff D ≤ 0 or R ≤ 1.00.
- **Budget** (soft 12M, hard 15M): step 0 632,934 + two segments × 3 × 652,416 + audit 75,264 + CP1 step 0 ≤ 100,000 + CP1 ≤ 4,322,160 + replays 90,045 = 9.13M worst case;
  13.46M if SAFE-215 has to be played here too.

## Limits

- The side effect on M98's Bomb trigger (above). SAFE-M-251 v SAFE-215 also differs by 36 more phases; M179's LATE-251 (report) isolates labels + inputs.
- The hit times read simulator values that are not on screen (QA-20). Policy alone = no shield, no rule.

## Amendment W1 — wall stop in segment 1 (T-20261128-606; before any training number was read)

- Segment 1 (run 50738761125): 48500 and 48700 reached 233 (EPYC 9V74, 14,170 s / 15,850 s); **48600 stopped at its 4.75 h wall limit after 231** (EPYC 7763, mean phase 915 s).
- 48600's phases 232 and 233 are trained in `m180-train-cont-20261221` from the gated resume state at 231, hard stop 128 + 2 × 25,088 + 200,704 = 251,008. The continuation path runs
  towards 251, so its stop is what ends it at 233: rc 1 is expected there.
- S1 is read on all 3 × 18 phases before segment 2 starts; 48600's segment 2 then starts from the continuation job at 233.
- Code after audit 37 (driver 350b359e): `amendment()` also matches the source job and takes a list of entries; `JOBS` gains the continuation job. `m180_report.py` gained the held-key
  label rule (supervisor ruling, Cycle 141), which opens only on an event "M180 Amendment A". No training, label or record code changed.

## Amendment B — CP1 on a fresh panel (supervisor, Cycle 142, T-20261128-608; before any game of SAFE-M-251)

- CP1 is played on M181's panel (S3L, S4L at 20,000 frames; S5E, S5N, S5H at 30,000; 16 seeds × 3 lineages, 240 pairs), REF = M181's SAFE-215 games. T-20261128-599's S4H and S5N
  rows are not played; its S6E row is report-only, against M179's committed games. **SUPPORTED** iff D ≥ +18 of 240 AND R ≥ 1.04 AND no lineage < REF − 3 AND D > 0 over the lineages
  without a held-key label AND all clears genuine AND the lowest-seed ARM clears replay equal. **FALSIFIED** iff D ≤ +2 or R < 1.00.
- Carried into `m180_cp1_eval.py`, its tests and `recount/cp1_raw_recount.py`. The worker who did this had not read M179's CP1 result (the brief and the event were extracted for him without
  the result). `--play-ref` is gone: if M181 does not deliver SAFE-215's games, CP1 stops and the supervisor is woken.
