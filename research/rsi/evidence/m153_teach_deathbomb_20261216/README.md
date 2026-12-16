# M153 — Teach the death-bomb to the policy itself (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261216-f.md`, lane B 1 (supervisor Cycle 110). LONG, run 1 of ≤ 3 (≤ 3 days). Training driver
`research/rsi/m153_teach_deathbomb.py` (thin wrapper over the pinned `m149_long_scale.py` dd48799c; the rule's source is the pinned
`m150_death_bomb.py` 3cf50043), evaluation driver `research/rsi/m153_learned_eval.py` (M111's learned-only child), tests
`test_m153_teach_deathbomb.py` (17).

**Why.** M150's death-bomb is a rule bolted on at test time. The training recipe teaches the opposite: at a decision right after a hit with a
Bomb in stock, the skill label is the executed skill, which is almost always "no Bomb". The state is easy to recognise (the player's own alive
flag and death timer are inputs), so a policy should learn it quickly. This is the project's goal (a learned skill).

**H153.** The M149 recipe with the DB rule active in the rollouts, and its Bombs as skill labels, gives a policy that survives and clears more
**alone** (no shield, no rule at test time) than the same training without it.

## Design

| Arm | Model | Training |
|---|---|---|
| **ARM = DBT-179** | SHORT-143 → indices 144–179, three lineages | M149 segment 1 byte for byte (schedule, caps, v1 fork in the rollouts, torch seeds, **the same rollout seeds 176000–178399 on purpose**) + ONE change: `db_rule` also requests a Bomb in the rollouts |
| **CTRL = SCALE-179** | M149's committed segment-1 models 9fba8f17… / 4eae00b7… / eb253291… | none (no new training) |

**The change.** At a rollout decision where the player is not alive, the death timer is > 0, the native skill mask allows a Bomb and no Bomb is
pending, a Bomb is requested. It enters the same request list as the M98 rule's Bombs, so the recipe treats it identically: executed skill 1,
stored with its log-probability under the policy's masked skill distribution, aux skill label 1 (oversampled like every label 1). The rule
reads the agent's own observation; nothing is privileged.

**Integrity (any failure → stop, wake the supervisor).** M149's conditions (manifest, window, parent, schedule, caps, lengths, seeds, model sha,
labels = Bombs the game accepted), plus per phase: the requests are exactly the window decisions the rule selects; every one is a label 1 and a
Bomb the game accepted with the player alive afterwards and no death counted; the stored log-probability equals an independent recomputation for
the executed skill (≤ 1e-4). Plus, on the same CPU vendor only: phase 144's rollout equals CTRL's up to the first DB request (otherwise
reported).

**Evaluation child** = M111's validation child: policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no
rule, cap 20,000. Two read-only layers are added (M97's native observer for the genuine-clear flags; a recorder of hits and death-window
decisions).

**Seeds (new; block 187000–187499 scanned free).**

| Row | CP1 (8) | CP2 primary (16) |
|---|---|---|
| S1H | 187000–187007 | 187020–187035 |
| S2H | 187100–187107 | 187120–187135 |
| S3E | 187200–187207 | 187220–187235 |
| S3N | 187300–187307 | 187320–187335 |
| S3H | 187400–187407 | 187420–187435 |

Pipelines 187990–187994. CP2 secondary: the committed M150 DB seeds S3L 180200–180215, S4L 175200–175215, S5N 185100–185115 (paired on purpose).
No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames; 20k cap. D = ARM − CTRL genuine clears. R = mean over the rows of the mean-value ratio. **Recall** =
share of hits with a Bomb allowed in the death window at which the policy's own Bomb is accepted in the window.

**CP1** (learned-only; 5 rows × 8 seeds × 3 lineages = 120 pairs, both arms).
- **PASS → self-continue:** D ≥ **+12** AND R ≥ **1.08** AND every clear genuine.
- **FALSIFIED (final):** D ≤ +2 OR R < 1.02. Anything else → stop this task, say so in the END.
- If ARM's recall is below 0.5, that is said first: the skill was then not learned, and the next step is the label weight, not the idea.

**CP2 = final.**
- **Primary** (learned-only, new seeds, both arms, 240 pairs): **SUPPORTED** iff D ≥ **+24** AND R ≥ **1.08** AND every clear genuine AND the
  lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ +5 OR R < 1.02. Else INDETERMINATE. Row claims
  (separate): D ≥ +10 % of the row's pairs AND ratio ≥ 1.03.
- **Secondary** (DBT-179 in M150's DB stack, ARM plays only; REF = the committed M150 DB episodes of SHORT-143; 144 pairs): "candidate for the
  stack" iff D ≥ **+10** AND R ≥ **1.03**; it would still need fresh seeds. D ≤ −10 → the stack keeps SHORT-143. Its runner is a thin
  rebinding of the pinned M150 child and is written when CP2 opens; its rule, rows and seeds are fixed here.

**Mechanism check (report):** recall per lineage; P(Bomb) of the skill head at window states over the phases; Bombs per episode while alive v in
the window; hits and real life losses per episode, with and without stock; entropy and value loss next to M149 segment 1.

**Limits (disclosed in advance).** H153 was formed after M150. The recent phases (from 108 on) hold no Stage 1 and no Easy or Normal Stage 3, so
S1H, S3E and S3N measure transfer. CTRL and ARM share rollout seeds by design. Three lineages share the evaluation seeds. A 1-frame reaction is
not human-like. Runner CPUs differ between jobs; training is bit-reproducible only on the same CPU vendor. M149 CP1's verdict does not matter for
this comparison.

**Budget:** ≤ 17M decisions (step 0 ≤ 0.7 + training 3.3 + CP1 ≈ 2.6 + CP2 ≈ 7.5), hard 20M; a shard's stop = min(its own worst case, its equal
share of what is left). Jobs ≤ 330 min. An episode cut by a stop makes the checkpoint INCOMPLETE. A runner job that fails before any counted
phase / episode may be relaunched unchanged, disclosed. A crashed episode follows T-20261128-470 (one unchanged re-run; a second crash = not
cleared; never dropped).

**Fallback:** FALSIFIED with recall ≥ 0.8 → lives are not what limits the policy alone; then fewer hits is the only lever.

