# step 0 Part B, attempt 2 — the NESTED-GUARD failure, kept unchanged

Attempt 2 (2026-12-25, lane A, run 1 of M199) is the game whose own step-0 gate caught the
defect this task found in itself. Its outputs are kept here **exactly as they were committed**
and are never read by any later check.

The game itself is clean on its face — six stages cleared on one credit, 105,010 decisions,
chain / account / M161 balance clean, every cleared stage genuine, hand-over gate clean, the
open-loop replay digest-equal — and eight of Part B's ten conditions pass. **The two that fail
are the two that matter:** `b4` (a release fired in a selected cell at stock >= 2) and `b5`
(the mechanism gate), because **no alive Bomb request ever reached this task's guard.**
`play_stage` called M195's stage, which installs M194's threshold guard on the very same
pinned `m152.install_hold` call this file wraps; the two wrappers nest, M194's ends up BELOW
and cancels every alive request before the release rule can look at `st.pending`. Stage 6's
`190729.hold2.json` reads 927 alive requests, all 927 cancelled; this task's `190729.hold3.json`
reads 0 alive requests.

Charged **210,020** (the pipeline game 105,010 and its pipeline replay 105,010) in
`budget_localb_2.json`. Fixed in `b23480db4d` — `play_stage` now calls M192's `_M192_PLAY` —
with two regression tests. Attempt 3 runs from scratch under `../pipeline/` and
`../budget_localb_3.json`.

Note for anyone reading the numbers: **the lives would have looked like a tidy null result**
(pure DBONLY against itself, L ~ 1.00). Only the mechanism gate objected.
