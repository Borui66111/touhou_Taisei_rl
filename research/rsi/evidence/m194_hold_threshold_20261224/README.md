# M194 — how far should the final stack hold its Bombs? (lane B, LONG, evaluation only)

Brief `claude/taisei-rsi-worker-brief-20261224.md`, lane B 3 (supervisor Cycle 162). Driver `research/rsi/m194_hold_threshold.py` (thin over the pinned
`m186_move_stack.py` 9167612c; no pinned file edited). Tests `research/rsi/test_m194_hold_threshold.py`.

**H194.** In the current best stack (MOVE policy, all layers on, M186), cancelling a pending Bomb request while alive **at stock ≤ 2**, instead of only at
stock 1, raises genuine clears on the Stage 6 panel. M193 measured the gradient on exactly this row with everything else equal — cancel nothing 18 clears of 72,
cancel at stock 1 (the shipped HOLD1) 62 — and the far end (cancel always) lost to HOLD1 on M152's old rows under the old policy, so the optimum is interior and
stock ≤ 2 is its only untested neighbour. M194 plays that neighbour and the far end on one panel and completes the curve.

**Arms.** Every arm is M186's MOVE stack call for call (FULL + LASER = DB + LIFE5 + SWEPT+BODY + AIM + moving lasers through M166's own installer, M182's MOVE
policy with M175's input hook and loader over M169's skip loader, M173's loaded-policy record, M186's 630-input record). The **one** difference is the Bomb hold.

| arm | threshold | cancels a pending request while alive at | note |
|---|---|---|---|
| `id` (step 0 identity only) | 1 | stock 1 | exactly M152's HOLD1, the shipped layer |
| `hold2` | 2 | stock 1 or 2 | the untested neighbour |
| `dbonly` | — | any stock | M152's DBONLY rule, the far end of the curve |

**How the threshold is built, and why there.** The pinned stack installer takes `hold1` as a **bool**, so a threshold is not expressible by a switch. The
pinned layer is therefore installed with `hold1=False` (M152's REF: installed, logs, cancels nothing) and one new guard of this driver does the cancelling —
`install_threshold`, on `m152.install_hold`'s pattern, reading **only the agent's own observation** (stock `obs player[6]` through `tsb.obs_stock`, alive
`obs skill_state[0]`): no oracle, no hidden state, no pinned file edited. `m152.install_hold` is called by the pinned `full_stack.install` after
`install_learned` and `install_db`, which is the one place where a request from **either** source (the M98 rule and the learned head) is visible, so this driver
wraps that single pinned call (`install_hold_wrapper`) and installs its own guard **first** and the pinned REF layer **on top of it**. The pinned layer's
post-super logic therefore runs after the cancellation and its record logs exactly the requests that survived, which keeps the pinned record check
(`m152.check_hold`: executed-while-alive == requested and not cancelled) true and self-consistent, with `cancelled == []` in it. The new guard's own record
`<prefix>.hold2.json` carries every alive request with its stock and the cancelled ones, every request seen while **not** alive (never cancelled, in any arm:
that is the death-bomb layer's business), and `check_hold2` ties the two records and the Bomb record together and fails closed.

**Seeds.** M186's panel, evaluation only, re-used on purpose, same caps (Stage 6 at 40,000): S6H 182856–182879, S6L 182880–182903; guards S5L 182904–182911,
S5H 182912–182919; 3 lineages. Pipelines 187756–187761. Comparators = M186's committed MOVE-stack and SAFE-stack games on the same seeds (`result.json`,
sha-checked against its manifest); never replayed.

**Checkpoints.** CP0 = the S6H row, both arms × 72 games: PASS for an arm iff its genuine clears **≥ 66 of 72** (M186's MOVE-stack has 62, so D ≥ +4) **and**
its value ratio **R ≥ 1.01** against M186's committed MOVE-stack games on that row. Arm-choice rule, fixed in the preregistration: most genuine clears on S6H,
tie → larger R, exact tie → `hold2`. No arm passes → H194 FALSIFIED at CP0, with the whole curve reported. CP1 = the chosen arm's full panel (its S6H games are
its own CP0 games — same arm, same seeds, same threshold, same library, so they are re-used and never replayed; S6L and the guards are played in the CP1 phase):
SUPPORTED iff D ≥ **+8** of 144 v MOVE-stack (108 of 144) and R ≥ **1.02** and the guard rows do not fall by more than 2 clears and no lineage falls by more than
3 and every clear genuine and the lowest-seed clear of each row replays digest-equal; FALSIFIED iff D ≤ 0 or R < 1.00; else INDETERMINATE. **Disclosed:** the arm
is chosen on the S6H row, which is half of the primary comparison, so CP1's D is optimistically biased; the never-seen S6L row is reported on its own, and if
S6L **alone** goes the other way (its D ≤ 0 or ratio < 1.00) the task is INDETERMINATE whatever the pooled number does.

**Step 0** (≤ 300,000; two Stage 6 games, not four — this box costs ≈ 0.23 s per decision with the independent swept recomputation, M193's lesson):
(i) **identity** — the new guard at threshold 1 reproduces the committed M186 MOVE-stack game with the **most** HOLD1 cancellations among those made on an Intel
runner, on every field and record and on its decision count. The hold record itself cannot be byte-equal (here the pinned layer is REF and logs only the
survivors), so it is compared by the derived equivalence `identity_hold_equal`: the new guard saw and cancelled exactly what the committed HOLD1 layer saw and
cancelled, and the pinned REF record holds the survivors. (ii) one pipeline game per counted arm (S6H 48600 / 187756–187757) with the independent swept
recomputation on: chain / account / balance clean, every layer's record check, replay digest-equal, at least one request cancelled and — for `hold2` — at least
one cancelled **at stock 2**, the one thing the shipped layer would not do. (iii) the guard's record per arm: cancellations by stock and source, and that no
request while not alive was ever cancelled. (iv) strict seed scan. (v) model gates.

**Budget.** step 0 ≤ 0.3M + CP0 ≤ 6.0M + CP1 ≤ 4.5M, soft 10M, hard 12M. CP0: 18 shards of 8 games; CP1: 12 shards of 10 games. Each shard's hard stop is its
**own worst case** and `label_procs` is 1 — M193's lesson, where a stop clipped below the shard's own worst case was filled by the in-flight worst-case reserves
and refused that shard's last game. Cut games → `m194-rest0` / `m194-rest1` within the phase cap, else INCOMPLETE.

**Files.** `checks/checks.json` step 0 (identity with the hold equivalence, one pipeline game per arm with its replay, the guard's records, seed scan);
`cp0.json` the CP0 screen with the curve; `result.json` CP1; `recount/raw_recount.py` an independent stdlib recount of both checkpoints from the raw records;
`SHA256SUMS`.

## Result

**H194 FALSIFIED at CP0** (`T-20261128-652`; CP0 measurement `T-20261128-651`, preregistration `T-20261128-648`). **CP1 was never played.** The whole task cost
**4,491,500** decisions — step 0 220,346 + CP0 4,271,154 — of the 6.0M CP0 cap and the 12M hard stop.

**Step 0 PASS** (220,346 ≤ 300,000; local Intel Xeon @ 2.10 GHz, pinned math env, torch 2.9.1 from PyPI, library `2aa28829…` built this session,
`validate_rebuilt_sim` 5/5 PASS):

- **Identity.** The `id` arm (threshold 1) reproduced the committed M186 MOVE-stack game **S5L 48500 / 182906** — the Intel-runner game with the most HOLD1
  cancellations — on **35 / 35** comparisons and on its decision count (**19,496 = the committed count**). The hold record is compared by the derived
  equivalence: **2,656 alive requests and 2,650 cancellations, both equal to the committed HOLD1 record's**, the pinned REF record holding exactly the
  survivors and cancelling nothing. Byte equality of that one record is expected false and is reported as such.
- **Pipelines** (S6H 48600 / 187756–187757, independent swept recomputation, both replays digest-equal): `hold2` 30,000 decisions, cleared, 3 deaths, 551 alive
  requests, **542 cancelled all at stock 2** (only 9 requests reached the pinned layer); `dbonly` 30,410, cleared, 2 deaths, 591 alive requests, all cancelled
  (stock 3: 361, stock 1: 230). No request while the player was not alive was cancelled in either arm.
- **Two driver changes**, both before the preregistration and before any counted game, both disclosed in `T-20261128-648`'s own limits: the guard fails closed
  on a sourceless pending Bomb **only while alive** (M150's death-bomb layer sits below it and sets `pending` itself while the player is not alive — the first
  version raised on that at the end of both pipeline games; that attempt stays charged at its worst case, 2 × 40,015, and its outputs are in
  `checks/pipeline-failed-attempt1/` per T-20261128-538), and `check_side_records` reads the guard's record from disk when M173's loader calls it before
  `with_hold2` has attached it. The identity game was not replayed: neither change touches the alive path or any record it writes.

**CP0** (144 counted games, 18 of 18 shards success, nothing cut, every clear genuine, death-bomb records clean, 4,271,154 decisions):

| arm | threshold | genuine clears of 72 | D v MOVE-stack | R | deaths | PASS? |
|---|---|---|---|---|---|---|
| `hold2` | stock ≤ 2 | **54** | −8 | 0.9598 | 229 | no (bar 66 and R ≥ 1.01) |
| `dbonly` | cancel always | **61** | −1 | 0.9939 | 151 | no |
| MOVE-stack (comparator) | stock 1, shipped | 62 | — | — | 201 | — |
| SAFE-stack (comparator) | stock 1, shipped | 47 | — | — | — | — |

Per lineage: `hold2` 16 / 19 / 19, `dbonly` 20 / 22 / 19, MOVE-stack 18 / 20 / 24. `recompute` and the independent stdlib recount from the raw records agree
with every count.

**The curve on this row is now complete, and it is not monotonic:** cancel nothing **18** (M193's `noh1`, `T-20261128-646`) → **stock 1, the shipped HOLD1, 62**
→ stock ≤ 2, **54** → cancel always, **61**. The shipped threshold is the best of the four points measured.

**Mechanism (report, decides nothing).** `hold2` cancelled 26,601 of 26,904 alive requests, **26,202 of them at stock 2 and only 399 at stock 1** — holding at
stock 2 means the stack hardly ever reaches stock 1, so what was a last-life safety rule becomes a near-permanent ban on proactive Bombs: it hoards them (538
native Bombs used against MOVE-stack's 740), is hit more often per 1,000 alive frames (0.2325 v 0.2050; lasers 0.1165 v 0.0975), and loses more lives per 1,000
alive (0.1089 v 0.0952), ending with 229 deaths against 201. `dbonly` cancelled all 35,698 of its alive requests and spends almost nothing proactively (rule
Bombs 0.0005 per 1,000 decisions v 0.0837), which makes it the **best survivor of all four arms** — the fewest deaths (151) and the lowest lives lost per 1,000
alive (0.0705 v 0.0952) — and still one clear short, because it is hit the most (0.2462 per 1,000 alive) and its clears run slightly longer (median 30,177
frames v 29,609). So what the shipped stock-1 hold buys is not survival but the right to spend a Bomb while there is still a life left to protect.

**Use.** HOLD1 (cancel a pending Bomb while alive at stock 1) stays the final stack's Bomb rule; the hold threshold is not a free tunable, and the question M193
opened is closed. Nothing was promoted and nothing was trained.
