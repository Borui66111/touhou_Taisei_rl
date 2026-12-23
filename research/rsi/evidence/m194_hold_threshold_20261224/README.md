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

(to be written when the checkpoints are in)
