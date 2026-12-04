# M65 — teacher v4 = base planner + oracle hit-backtracking (capability gate)

Brief: `claude/taisei-rsi-worker-brief-20261203-d.md` task M65 (rank 2), dispatched by the supervisor (Cycle 30,
2026-12-04 13:12 SGT). Driver: `research/rsi/m65_teacher_v4.py`; tests: `research/rsi/test_m65_teacher_v4.py`.
Base commit 39ccdfc4 (ledger last T-20261128-200).

## Preregistration (written before any gate episode; ledger T-20261128-201)

**Hypothesis H65 (brief):** a privileged teacher that plays the base planner and, at each hit, rewinds k decisions
and takes an oracle-safe action passes the deterministic death points that cap v3-m3 on Normal (2/16) and v3.1 on
Stage 3 Easy (7,367.25, all game over). Mechanism: M62 (Normal, 0/46 trapped, median 9/18 safe at k = 15) and M59
(Stage 3, 1/71 trapped) say a surviving action almost always exists 15–60 decisions earlier.

**Design (the brief's, made concrete):**

| Item | Value |
|---|---|
| Base planner | Stage 1: v3-m3 (first argmax of `risk_aware_scores_geom(obs, m36.raw_enemy_bullets, 3)`, unmasked; = M37/M56/M62). Stage 3: v3.1 (`risk_aware_scores_geom(obs, m49.raw_enemy_bullets_v31[:6], 3, velocity_mode='fd_nomove')`; = M49/M59). Skill NONE on every step. |
| Hit | M57 rule: decision t with pre alive and post not alive (alive flag). |
| Play | a forked probe child plays the base planner from the committed state to the next hit t (or the end). For k = 15, then 30, then 60: s = t − k (skipped if s < 0 or before the floor = the decision after the last accepted hit); safe set at s by the M62 method (18 actions held 8 frames, then the base planner to H = 120, `alive_drop`; `m25.fork_jobs` / `m25.continuation_policy` unchanged). SAFE = survives H, or the episode ends inside H without a hit. Non-empty → take the safe action with the best base-planner score at s (tie → lowest index), hold it 8 frames, continue with the base planner. Empty at every k → hit accepted (trapped), floor moves past it. |
| Caps | 60 backtracks per episode (a backtrack = one applied safe action); per-episode search ceiling 100k decisions (Stage 1) / 80k (Stage 3) incl. the replay: before every probe (and every rewind) the worst case of one more round + the base-only tail + the replay must fit, else search stops and the base planner plays on. Both stops are counted per episode. |
| State restore | forward = stepping committed actions in-process; backward = reset + re-simulation of the committed prefix, every replayed post state checked against the stored one (fail closed). |
| Counting | an outcome counts only after a from-scratch re-simulation of the final action sequence (separate plain process, no fork / shim, `torch_ppo.evaluate` + M56's `State.difficulty` observer) reproduces every per-decision post state (logical frame, x, y, alive, deaths) and the report agrees (won, cleared, deaths, alive frames, frames, Bombs). The replay's report is what is counted. |
| Difficulty | passed explicitly; checked against `State.difficulty` at reset and every pre-step state of the parent and probe (Normal 2, Stage 3 Easy 1) and on every replay step. |
| Gate seeds | Stage 1 Normal dev 42152–42167, 20k cap; Stage 3 Easy 42152–42159, 10k cap. |
| Report-only seeds | Stage 3 Easy 42160–42167, run after all primary episodes, seed order, only while the hard stop allows. |

**Preregistered criteria (brief verbatim, component verdicts):**
- **Normal:** SUPPORTED clears ≥ **12/16**; FALSIFIED clears ≤ **6/16**; else INDETERMINATE.
- **Stage 3:** SUPPORTED S8 ≥ **8,840** (1.20 × 7,367) or ≥ **2 clears**; FALSIFIED S8 < **7,735** (1.05 ×); else
  INDETERMINATE. S = 10,000 if truncated else alive frames; S8 = mean over 42152–42159.
- **Bombs 0 in both** (any Bomb → that component INDETERMINATE). Any gate episode failed or not reproduced by the
  replay → that component INDETERMINATE.
- Not a verified improvement by itself (privileged teacher); it is the label / demo source for the next student task.
- Next by verdict (brief): any component SUPPORTED → G6 LONG candidate (v4 labels/demos for the students on that
  stage); both FALSIFIED → look-ahead depth / continuation set is the limit; supervisor decides.

**Report only:** backtracks per episode; hits avoided vs accepted (trapped); cap / search-budget stops; wall time per
hit; Stage 3 42160–42167; final action traces (re-simulatable demonstrations) + DATASET_CARD.
**Cut before the preregistration (written now):** Stage 1 Easy v4 on the 16 dev seeds — the brief allows it only if
≤ 0.3M; the check episode costs 53k decisions on Normal, so 16 Easy episodes project to ≈ 0.6–0.8M > 0.3M.

**Budget:** hard stop **3.0M** decisions incl. checks and oracle frames; worst case = checks 241,058 + 16 × 100k +
8 × 80k = 2,481,058 ≤ 3.0M (the report-only seeds only use what is left); every process ≤ 2 h; whole run ≤ 3.5 h
(projected 0.18 h on 2 cores for the primary episodes). SGT-day 2026-12-04 ≈ 1.18M before this task.

## Checks (before the preregistration) — `checks/checks.json`, PASS, 241,058 decisions

- **(a) Base-planner identity** (driver with backtracking off, dev 42152, both through the driver and the replay):
  Stage 1 Normal = M56's committed `eval/v3m3/eval_42152` trace on all 9,691 rows (actions and post states), replay
  difficulty [2]; Stage 3 Easy = M49's committed `eval/p2_s3_v31/42152` trace on all 9,752 rows, replay difficulty
  [1]. These two dev episodes reproduce committed base-planner results (no new information).
- **(b) Seed scan:** check seeds 95000 (Stage 1 Normal) and 95001 (Stage 3 Easy) appear under no seed-named key in
  5,063 evidence json/jsonl files (27,046 seed integers; M64 method) and lie outside every used block (dev, sealed,
  44000–44015 M66 replication, all training blocks); no literal in the ledger.
- **(c) Full v4 check episodes on the check seeds** (not gate seeds): 95000 Normal — 4 hits, 4 backtracks (all
  k = 15), replay reproduced; 53,433 decisions incl. replay. 95001 Stage 3 — 8 hits, 7 backtracks, 1 accepted;
  replay reproduced; 65,062 decisions. (Their outcomes are not gate evidence.)
- **(d) Fork-vs-fresh fidelity:** 20 (state, action) pairs from the check episodes' safe-set evaluations (10 per
  stage, states ≤ decision 6,000, fixed RNG): a plain process re-simulates the committed prefix and runs the
  continuation in-process; **20/20 equal** on digest_end, digest sequence, alive, death frame, frames.
- **(e) Projection:** expected primary ≈ 1.38M decisions, 0.18 h on 2 cores; worst case fits the hard stop.

Environment: library `libtaisei_sim.so` sha256 1325f6bd… (`build_rebuilt_sim.sh` + shared SDL3 3.4.12;
`validate_rebuilt_sim` PASS), nothreads shim a8e7beee… (`oracle_nothreads.c`), torch 2.9.1+cu128 CPU, Python 3.13.
Driver sha256 93ccb7d1… (m65_teacher_v4.py); reused unchanged: m25 cd3d83d5…, m56 7cfff759…, m49 a7d556a1…,
m36 5f3513cb…, risk_aware_teacher 14caa1f7….

## Result (ledger T-20261128-202) — **Normal SUPPORTED, Stage 3 SUPPORTED** (both by the preregistered rule)

Run 13:34–13:47 SGT (2 cores; `jobs.json`), driver unchanged since the preregistration commit be40e4ee. All 32
episodes rc 0; **every episode reproduced by the from-scratch replay** (all post states + report), difficulty
[2] / [1] on every step, Bombs 0 and Bomb attempts 0 everywhere. `m65_teacher_v4.py recompute` → result and
DATASET_CARD reproduced, 0 manifest mismatches.

| Component | v4 (this run) | Base planner (reference) | Rule | Verdict |
|---|---|---|---|---|
| Stage 1 Normal, dev 42152–42167, 20k | **16/16 clears, 0 deaths** (clear-as-cap 20,000) | v3-m3 2/16, 46 deaths (M56) | SUPPORTED ≥ 12/16 | **SUPPORTED** |
| Stage 3 Easy, 42152–42159, 10k | **S8 10,000** (8/8 truncated at the cap alive, 0 deaths, 0 clears) | v3.1 7,367.25, all game over (M49) | SUPPORTED S8 ≥ 8,840 | **SUPPORTED** |

Report only:
- **Search:** 103 hits seen over the 24 gate episodes, **103 avoided, 0 accepted (trapped)**; resolved at k = 15: 99,
  k = 30: 1, k = 60: 3; 0 episodes at the 60-backtrack cap; 3 Normal episodes (42154, 42156, 42162) reached the
  search ceiling late and finished with the base planner (still cleared, 0 deaths). Mean wall ≈ 4.7 s per hit.
  Normal: 60 hits, of which 16 at M62's first death window (3,240–3,260) and 7 at the second (4,580–4,600) — the
  planner's fixed death points are the ones backtracking removes. Stage 3 safe-set size at the resolving k:
  median 5 of 18 (min 1).
- **Stage 3 42160–42167 (report-only, all 8 run):** mean S 10,000 (8/8 truncated); one accepted (trapped) hit on
  42162 (1 death, 9,929 alive frames), all other hits avoided.
- **Ceiling caveat:** on Stage 3 the 10k cap binds on every episode, so S8 = 10,000 is a floor of v4's ability
  (no Stage 3 clear can be observed at this cap); the clear criterion was not reachable.
- Stage 1 Easy v4: cut before the preregistration (projected > 0.3M).

**Decisions 1,898,176** (checks 241,058 + run 1,657,118: Normal 16 × 41–59k, Stage 3 gate 8 × 48–65k, report-only
8 × 39–59k; every episode incl. its replay; hard stop 3.0M). Every process < 2 min. SGT-day 2026-12-04 ≈ 1.18M +
1.90M ≈ 3.08M.

Files: `s1n/<seed>.*` and `s3e/<seed>.*` — `.actions.jsonl.gz` (final v4 action sequence = re-simulatable
demonstration), `.replay_trace.jsonl.gz` (compact per-decision trace of the replay), `.report.jsonl.gz` (counted
report), `.replay_check.json`, `.v4.json` (search log: every hit, every k tried, safe sets, chosen action, costs),
`.views.jsonl.gz` (driver post states), `.m56obs/.m56meta` (difficulty observer); `result.json`;
`DATASET_CARD.json`; `SHA256SUMS`.

**Not a verified improvement by itself** (privileged teacher, per the brief). By the brief's rule both components
SUPPORTED → G6 LONG candidate: v4 labels / demonstrations for the students on Stage 1 Normal and Stage 3.
Note for that task: these demonstrations are on the dev seeds 42152–42167 — a student trained on them must be
evaluated on other seeds (e.g. a fresh block), or v4 must be re-run on training seeds.
