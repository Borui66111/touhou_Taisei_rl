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

(filled in at the CP1 verdict)
