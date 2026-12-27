# SEALED-5 — BLOCKED before any sealed episode (driver defects; no sealed seed played)

Brief `claude/taisei-rsi-worker-brief-20261221.md`, lane A 2 (supervisor Cycle 139). G2 record: T-20261128-596 (human_review, first SEALED-5 commit). Driver
`research/rsi/sealed5_eval.py` d2b233c9…, **unchanged**, as the brief requires. The dev / non-sealed pipeline checks were run on 2026-12-21; they crashed. **Block 5 (43064–43079) is
untouched, and no SEALED-5 preregistration exists.**

- **Defect 1 (lines 312, 351):** the agent's decision count is read as `['ep']['decisions']`; the record of M166's child has `decisions` at the top level. In `checks` this is a
  crash before `checks.json` is written, so `run` refuses. In `run` the error is caught and every agent episode is charged its worst case (16 × 30,015 = 480,240 of 500,000), so
  the teacher reference would have been cut by the budget guard.
- **Defect 2 (lines 347, 376):** `checks` and `run` name the agent folder in the parent process, which never calls `rebind()`: the files go to `…/sealed5dev_laser_short143_of_48600/`.
  `finalize` calls `rebind()` first and looks under `…/sealed5_laser_short143_of_48600/`. It would have reported all 16 agent episodes as "not run" after the block was spent.
- **What the checks do show** (`checks_blocked.json`; the driver's own comparison functions on the finished files, nothing replayed): see `agent_check_identity_pass` and
  `teacher_check_identity_pass`. The episode path itself is therefore not in doubt; the bookkeeping around it is.
- **Why it was not fixed here:** the brief releases the driver "unchanged", audit 35 covers exactly this file, and a sealed block can be played only once. A changed driver needs the
  supervisor's ruling (and the auditor's look). Proposed fix, not applied: `checks_blocked.json` → `proposed_fix_not_applied`.
- **Also disclosed:** no ledger event recorded audit 34's PASS, which the driver requires. The G2 record quotes the brief's words "audit 34's PASS event" and so satisfies that text
  match by accident. The pass itself is real (auditor's run 34, 2026-12-18; run 35 "SEALED-5 may run"), but a sourced record should precede the plan.
