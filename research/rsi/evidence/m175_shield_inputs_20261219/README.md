# M175 — the final shield's hit times as extra policy inputs, learned in closed loop (lane B, LONG, run 1 of ≤ 3)

Brief `claude/taisei-rsi-worker-brief-20261218-e.md`, lane B task 4 (supervisor Cycle 131). Driver `research/rsi/m175_shield_inputs_train.py` (training; the CP2 games get their own driver later), tests `test_m175_shield_inputs_train.py`.

**H175.** M169's recipe (own moves executed, final shield labels, L_safe 1.0, skip layer trained), run from SAFE-215 with M172's new inputs (the final stack's shield first-hit frames per held move), makes a policy SAFE-L-251 that clears more, alone, than lane A's M174 SAFE-251 (same start, recipe and phase count, old inputs). Single switch = the inputs.

## Design (fixed before any training phase)

- **Thin wrapper** over lane A's pinned `m174_second_round.py` (5002a6a7) and `m172_shield_inputs.py` (17376711); neither is edited. M174's module globals are rebound to M175's names (task, marks, out dir, jobs, children, rollout block), then M174's own `rebind174` hands them down the pinned stack (M169's phase child unchanged).
- **Inputs.** After M157's swept block, the TSKILL3 block keeps its 66 values (x[546:612]; the swept time-to-impact inputs at x[552:570] exactly as M169) and gains 18 values = `m172.encoded(m172.Final().first(snapshot))` → 630 inputs. Final's histories restart whenever the snapshot frame goes back (episode start), checked against the steps log on every phase.
- **Policy.** `add_in` = Linear(18 → 128, no bias) added to the first layer's pre-activation, **zero-initialised**, registered last (index 12, after the skip layer), its Adam state zero (step 0); every other parameter keeps SAFE-215's exact Adam state. The skip layer and L_safe read x[552:570] as in M169. Checkpoints carry input_dim 630 and `add_in`.
- **Records** per phase `<chain>/inputs175/phase<j>.json`: calls = M157's swept calls, resets = the steps log's episode starts, stored X[:, 612:630] = encoded(Final's frames) on every row, Final's cost, add_in before / after (finite, moved, Adam state), and the killer (`m155_contact_check.killer`) of every alive → not-alive step of the rollouts. A failed record deletes the phase's state file (the chain stops).
- **Window** = SAFE-215's indices 208..215 by digest-checked replay; the restore child records Final's frames on the replayed observations and appends the 18 columns to X before M157's own exit record and before the window / audit read the file (m114's replay stores a literal 612 columns; its summary keeps the 612-column sha).
- **Rollout seeds:** new lane-B block 188456–189355 (48500: 188456–188755, 48600: 188756–189055, 48700: 189056–189355), counter from 0. The recipe's rollout-range guard (`m149.LANE_A149`, named lane A since M143) is set to 180000–189999 for it; the window restore keeps 170000–179999 (SAFE-215's block). Seed scan (`seed_scan.json`): this block, CP2 182552–182631 and pipelines 187570–187579 are free (380,254 files and the ledger).
- **Audit phases** 219 / 223 / 224 (as M174).

## Step 0 (local, Intel Xeon @ 2.30 GHz, lineage 48600, math env as always) — PASS

| Part | Result |
|---|---|
| (c) M174's step 0 under M175's names | PASS: window 208..215 digest-equal (8 × 25,088); start = SAFE-215 2f979091 with skip layer and Adam state; counter 0; plumbing phase 216 (S3 Hard, 25,088) played twice → every committed file, every record incl. inputs175, the index-216 model and state equal; all records ok; add_in moved (max 0.0208, norm 0.245), Adam state carried |
| (a) identity | PASS: SAFE-215 under M169's evaluation child with the new inputs and add_in = 0 replays M169's committed CP3 game s3h / 48600 / 182432 (made on an Intel runner): every record field, every per-decision row and the report equal; at all 14,936 policy calls the logits and value equal those of the unwidened 612-input SAFE-215 on x[:612] bitwise (0 differ) |
| (b) inputs = the shield's frames | PASS: M166's id160 identity episode (S5N 48600 / 185113) through M172's own check with this driver's append path: encoded shield frames = the 18 appended values on 15,056 of 15,056 observations, one reset, every identity field equal |
| (d) cost (bar ≤ 2.0) | PASS: phase wall / (phase wall − Final's own time) = **1.80** (1,782 s / 988 s); Final 31 ms per observation in the training phase (16 ms in the replays). The plumbing phase took 1,753–1,782 s here v 927–933 s for M174's committed local plumbing (1.91 ×, another session's machine) |

Decisions played: 280,872 (250,880 + 14,936 + 15,056; limit 500,000).

**Disclosed.**
1. Two first attempts of (c) failed at once in every window-restore child (the pinned m114 replay writes into a literal 612-column array; first with no fix, then with a numpy shim that could not reach m114's function-local import). Each child died at its first stored observation, so almost nothing was played, but the budget file charged the worst case, 200,704 per attempt. `checks/aborted_attempt2_train/` keeps the second attempt's record. The fix (append the 18 columns inside the restore child, see Design) was made before any passing run.
2. My first (a) run played the game to its end but my helper skipped the runner's step that assembles `<prefix>.json` (M163's `assemble`, which the evaluation runner calls after the child). I called that same function on the finished files and the comparison then used them (`reused: true`); the helper now goes through the runner's `shim('run')._run`. Only the step-0 identity helper changed after (c) ran; the phase, restore and model code are unchanged since.
3. M174's result (H174 FALSIFIED at its CP1 plateau, T-20261128-581 / -582, with the killer counts that are this task's CP1 control) was read before this plan. The brief says an M174 plateau miss does not stop M175; nothing here was changed because of it.

## Criteria (preregistered in the ledger, `M175 preregistration`)

- **CP1** (training 216..251, 3 runner jobs, hard stop 1,104,000 each, expected 3,311,616 incl. window): PASS iff integrity is clean (all 108 phases: M163's lineage report, death-bomb, swept, own-move, safe-set and skip records as M169 / M174, every inputs175 record ok; audit 3 of 3; every requested death-bomb accepted) AND laser + body hits per 1,000 alive decisions over 240–251, pooled, ≤ 0.85 × M174's same phases. Counter: life losses of the rollouts, killer = `m155.killer` at the alive → not-alive step; per-phase total = committed life losses. Control (lane A's killer replay, T-20261128-582): 72 (43 laser + 29 body) in 895,344 alive = 0.080416 → **bar 0.068354**. Miss → stop, wake the supervisor.
- **CP2 = final** (after an unambiguous CP1): SAFE-L-251 v SAFE-251, policy alone, both played, fresh seeds S4H 182552–182567 (20k), S5E 182568–182583, S5N 182584–182599, S5H 182600–182615 (30k), S6E 182616–182631 (40k), 3 lineages, 240 pairs. SUPPORTED iff D ≥ +16 AND R ≥ 1.04 AND all clears genuine AND the lowest-seed SAFE-L-251 clear of each row replays digest-equal; FALSIFIED iff D ≤ +2 OR R < 1.00; else INDETERMINATE.
- Budget ≤ 13M, hard 15M.

## Limits

- The new inputs read simulator values not on screen (laser death_time, timespan, time_shift, speed; QA-20). Policy alone = no shield, no rule.
- CP1 compares rollout statistics of different seeds; the CP1 control rests on 72 laser + body hits.
- The phases are ≈ 1.8 × slower than M174's. On a slow runner (M174's 48700 job took 3.5 h on a Xeon 8370C) a job may reach its 4.75 h wall limit before index 251; then CP1 is incomplete: stop and wake the supervisor (a continuation would need its own amendment).

Files: `checks/` (step 0: `checks.json`, `train/`, `identity/`, `shield/`, `aborted_attempt2_train/`), `seed_scan.json`, `SHA256SUMS`.

## Run 2 additions (lane B, supervisor Cycle 133), code only, committed before CP1 was read

- **Continuation path** `research/rsi/m175_continue.py` (+ `test_m175_continue.py`), for "M175 Amendment A", which the supervisor pre-authorised for one case only: a training job that stopped before 251 (wall limit or crash). The resume checkpoint is gated (file == resume state == the job's SHA256SUMS). The FIFO is rebuilt as the chain's indices k−7..k by digest-checked replay (index ≤ 215: M175's window child on SAFE-215's chain; ≥ 216: M175's audit child on the stopped chain). The counter continues from the resume state. Indices k+1..251 run in M175's own phase child, unchanged. The stopped chain's committed per-phase outputs of 216..k are copied, sha-checked, into the new chain dir, because the phase child reads their steps logs. The amendment event is written and the job `m175-train-cont-20261219` launched **only if a job actually stopped**.
  - **Budget note:** the rebuilt window costs 8 × 25,088 = 200,704 again. The firing text's per-lineage stop (1,104,000 − charged) leaves 128 + (251 − k) × 25,088, so it has no room for that replay (`m175_continue.py stops`).
- **Continuation check** (job `m175-contcheck-20261219`, one runner, lineage 48600, ≤ 480,000): chain A is the uninterrupted path (window 208..215, phases 216 and 217). Chain B continues from A's committed resume state at 216 (window 209..216, then phase 217). PASS iff the work dirs at 216 are equal (window arrays, labels, model, state) AND phase 217 is equal on every committed file and record AND the chain dirs are equal file for file (json without wall-time keys and own paths). The rollouts of 216 / 217 use M175's own 48600 block, i.e. they are the training job's games.
- **CP2 driver** `research/rsi/m175_cp2_eval.py` (+ `test_m175_cp2_eval.py`): a thin wrapper over lane A's pinned `m174_cp2_eval.py` (effcfe76), rows / seeds / caps / criteria as preregistered (tests compare them with T-20261128-584). REF = M174's committed SAFE-251 (sha-pinned). The ARM child adds M175's two training-time patches (`hook_swept`, `install_model`), as M175's step-0 identity child does. Nothing is played before an unambiguous CP1. Separate raw recount: `recount/cp2_raw_recount.py` (no project imports).
