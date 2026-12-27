# M193 — does the stack's Bomb layer cause HYB-M's stack loss? (lane B, LONG, evaluation only)

Brief `claude/taisei-rsi-worker-brief-20261223-b.md`, lane B 3 (supervisor Cycle 158). Driver `research/rsi/m193_layer_switch.py` (thin over the pinned
`m189_hyb_stack.py` f219d26d; no pinned file edited, no new rule, no copy of a layer). Tests `research/rsi/test_m193_layer_switch.py`.

**H193.** HYB-M loses in the final stack (65 v MOVE 108 of 144, M189) because the stack's Bomb layers are tuned around a policy that bombs early and often: with
the death-bomb layer (DB) and / or HOLD1 switched off, the final stack with HYB-M as its policy beats the current best stack (MOVE, all layers on, M186).

**Arms** (the policy of every arm is M185's hybrid HYB-M; only the switch dict handed to M166's own installer differs, the existing layer-switch mechanism —
`db` off = M150's layer only logs, `hold1` off = M152's REF arm, which only logs):

| arm | db | hold1 | other switches |
|---|---|---|---|
| `id` (step 0 identity only) | on | on | M186's: life5, SWEPT+BODY `ltc`, AIM |
| `nodb` | **off** | on | M186's |
| `noh1` | on | **off** | M186's |
| `nob` | **off** | **off** | M186's |

**Seeds.** M186 / M189's panel, evaluation only, re-used on purpose, same caps (Stage 6 at 40,000): S6H 182856–182879, S6L 182880–182903; guards S5L
182904–182911, S5H 182912–182919; 3 lineages. Pipelines 187750–187755. Comparators = M186's committed MOVE-stack / SAFE-stack and M189's committed HYB-stack
games on the same seeds (`result.json`, sha-checked against their manifests); never replayed.

**Checkpoints.** CP0 = the S6H row, 3 arms × 72 games: PASS for an arm iff its genuine clears ≥ M186's MOVE-stack on that row (62 of 72) and its value ratio
R ≥ 0.98. The arm-choice rule, fixed in the preregistration: most genuine clears on S6H, tie → larger R, exact tie → `nodb`, `noh1`, `nob`. No arm passes →
H193 FALSIFIED at CP0. CP1 = the chosen arm's full panel (its S6H games are its own CP0 games — same arm, same seeds, same switches, same library, so they are
re-used and never replayed; S6L and the guards are played in the CP1 phase): SUPPORTED iff D ≥ +10 of 144 v MOVE-stack and R ≥ 1.02 and no lineage below
MOVE-stack − 3 and every clear genuine and the lowest-seed clear of each primary row replays digest-equal and the guard rows do not fall by more than 2 clears;
FALSIFIED iff D ≤ 0 or R < 1.00; else INDETERMINATE.

**Files.** `checks/checks.json` step 0 (identity, one pipeline game per arm with its replay, the switch effect, seed scan); `cp0.json` the CP0 screen;
`result.json` CP1; `recount/raw_recount.py` an independent stdlib recount of both checkpoints from the raw records; `SHA256SUMS`.

## Result

- **Step 0 PASS** (183,721 ≤ 300,000; local Intel Xeon 2.80 GHz, pinned math env, torch 2.9.1, library 038b54dc…, `validate_rebuilt_sim` PASS; `checks/`):
  identity — the ID arm reproduced M189's committed HYB-stack game S5L 48600 / 182910 (both switched layers acting in it) on 28 / 28 comparisons, side records
  clean; one pipeline game per arm (S6H 48600 / 187750–187752): `nodb` 30,815 (cleared), `noh1` 29,012, `nob` 23,562, every layer record check clean, 3 / 3
  replays digest-equal; switch effect — `nodb` db off, 0 requests, HOLD1 still cancelling 177; `noh1` hold arm `ref`, 0 cancelled, 4 suppressed; `nob` both off,
  3 suppressed (7 suppressed firings over the three games, bar ≥ 1); seeds 187750–187755 free (strict), 24 / 24 model gates equal. **Preregistered:
  T-20261128-644** (CP0 and CP1 together, with the arm-choice rule). Two deviations, both made before the preregistration and before any counted game and both
  disclosed in it: the step-0 limit was raised **twice — 150,000 (brief) → 200,000 → 300,000** (this task plays one identity + three ≈ 30,000-decision Stage 6
  Hard pipeline games + three replays, against M189's one game + one replay; the second raise followed a trip at the third replay by 174 decisions), and step 0
  requires **one** suppressed firing over the three pipeline games rather than one per arm (the records prove per arm that the layer is off and never acted,
  while whether DB fires in a single game is a coin toss — M189's games have 0–1 requests each). T-644's own `limits` text names the first raise only; the
  correct figure is 300,000, as `metrics.step0_limit` and the observation of that event already record.
- **CP0 → H193 FALSIFIED at CP0** (`cp0.json`; job `m193-cp0-20261223`, 24 shards of 9 + the rest wave `m193-rest0-20261223`, 216 games, 5,576,170 decisions;
  runs 51343003562 / 51343047159 / 51343092482 / 51343158386 / 51343202720 / 51343248687 / 51343335078 / 51343383685 / 51405815840). Genuine clears on
  M186's S6H row, of 72, against the bar of **62** (M186's committed MOVE-stack) and R ≥ 0.98:

  | arm | clears | D v MOVE | R | lineages (48500 / 48600 / 48700) | deaths | verdict |
  |---|---|---|---|---|---|---|
  | `nodb` (DB off) | **41** | −21 | 0.8859 | 11 / 12 / 18 | 190 | miss |
  | `noh1` (HOLD1 off) | 18 | −44 | 0.7067 | 8 / 4 / 6 | 221 | miss |
  | `nob` (both off) | 18 | −44 | 0.7064 | 8 / 4 / 6 | 221 | miss |
  | M186 MOVE-stack (comparator) | 62 | — | — | 18 / 20 / 24 | 201 | — |
  | M189 HYB-stack (comparator) | 41 | — | — | 12 / 11 / 18 | 187 | — |

  No arm passes either condition, so **H193 is FALSIFIED at CP0** and the task ends there; no arm was chosen and CP1 was never played. All 216 clears genuine,
  death-bomb records clean, nothing cut in the final row. `recompute` and the independent stdlib recount (`recount/cp0_raw_recount.json`) equal.
- **Mechanism (report; decides nothing).** The two layers behave as switched: `nodb` suppressed 138 death-bomb requests over its 72 games and still cancelled
  11,799 HOLD1 requests; `noh1` and `nob` cancelled 0 of 230 cancellable requests. Switching DB off changes the games but not the outcome — `nodb` lands on
  **exactly M189's 41 clears** (D 0 v HYB-stack, R 1.00005; per lineage 11 / 12 / 18 v 12 / 11 / 18, 190 deaths v 187, the same clear-frame band). Switching
  HOLD1 off is the opposite of the hypothesis: clears fall to 18 (D −23 v HYB-stack), deaths rise to 221, lives lost per 1,000 alive 0.1255 v 0.0929, alive
  frames 1.76M v 2.01M, and rule Bombs per 1,000 decisions 0.2974 v 0.1693 while learned Bombs fall 0.0991 v 0.1411 — with the stock-1 hold removed the stack
  bombs itself out of its last life, is hit less often (0.129 v 0.200 per 1,000 alive) and still ends fewer games alive. `noh1` and `nob` are nearly identical
  (18 clears each, identical clear-frame band), because with HOLD1 off the death-bomb layer has almost nothing left to do (2 and 22 requests).
- **Use.** The stack's Bomb layers are **not** what loses HYB-M its stack games: with them at M186's settings or with DB switched off, HYB-M as the stack's
  policy clears 41 of 72 where MOVE clears 62, and the gap is the policy's, not the layers'. HOLD1 is load-bearing for this policy and must stay on. M193 total
  **5,759,891** decisions (step 0 183,721 + CP0 5,576,170; soft 10M, hard 12M, CP0 cap 7.5M); CP1's ≈ 4M was never spent.
- **One infrastructure event, recovered as preregistered.** Shard 12 settled 8 of its 9 games at 220,059 of its 301,510 stop and its 9th game
  (`s6h noh1 of 48700 / 182878`) was refused by the pinned fan-out budget code, because the concurrently running jobs' *worst-case* reserves filled the shard
  stop (`Budget.reserve`); its run 51343202720 is `completed failure` on that job and the games it did deliver are intact. The game was replayed unchanged in
  the preregistered rest wave (`rest-stops --phase cp0 --used 5,738,846` → one shard, stop 40,015) and the row was collected only once all 216 games were in.
