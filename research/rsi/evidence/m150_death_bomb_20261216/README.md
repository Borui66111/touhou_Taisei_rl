# M150 — Use the Bomb that is still in stock when the player is hit (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261216-d.md`, lane B 1 (supervisor Cycle 107). LONG, run 1 of ≤ 2. Driver
`research/rsi/m150_death_bomb.py` (thin wrapper over the pinned `m145_short_fresh.py` 23191890), tests `test_m150_death_bomb.py` (16).

**Why.** Taisei gives a 12-frame window after a hit; a Bomb inside it cancels the life loss. On the weak rows 38–96 % of the real life losses
happen with a Bomb in stock, and a real life loss refills the stock to 3, so those Bombs are simply lost. No rule ever asked for a death-bomb.

**H150:** in the current best stack, requesting a Bomb at the first decision after a hit, whenever the game allows one, turns many life losses
into Bombs and raises genuine clears on every row.

## Design

**The rule (fixed before any episode, no tuning).** At a decision where the player is **not alive** AND `death_timer > 0` (the player's own
state: obs `timing[1]`, `skill_state[0]`) AND `torch_ppo.skill_action_mask(obs)` allows a Bomb AND no other layer has a Bomb pending → request
a Bomb. Movement, shield, M98 rule and learned Bomb head are unchanged. If refused, ask again at the next decision while the conditions hold.
Nothing privileged: no oracle, no hidden state.

**Arms.** SHORT-143 (three lineages) plays both, in the M121 ARM stack (M145's child, same calls in the same order). **DB** = rule on.
**REF** = the layer installed but disabled: it only logs what it would have asked for. The stack stays fixed, whatever M148 finds.

| Row | Cap | CP1 seeds (DB only; REF = committed M145 ARM) | CP2 seeds | CP2 REF |
|---|---|---|---|---|
| S3H | 20k | 169200–169215 | 169216–169231 | committed M145 |
| S4H | 20k | 169300–169315 | 169316–169331 | committed M145 |
| S4N | 20k | 168000–168015 | 168016–168031 | committed M145 |
| S3L | 20k | 180200–180215 | 180216–180231 | committed M145 |
| S2L / S2H / S4L | 20k | — | 175000–175023 / 175100–175123 / 175200–175223 | committed M148 COMB, read only after M148's result event |
| S5E / S5N / S6E | 30k | — | 185000–185015 / 185100–185115 / 185200–185215 (**new**) | played here |

CP1 = 192 pairs (12 shards of 16). CP2 = 552 pairs, 696 episodes (18 shards of 38–39). Pipelines 185990 / 185991. No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = DB − REF genuine clears. R = mean over the rows of the mean-value ratio.

**CP1.** **PASS → self-continue:** D ≥ **+24** AND R ≥ **1.08** AND every clear genuine. **FALSIFIED (final):** D ≤ +4 OR R < 1.02. Anything else, or
any integrity failure → stop this task, take the next one.

**Integrity.** Every accepted death-bomb is confirmed natively (Bomb count up, player alive, stock 3 → 1 / 2 → 0 / 1 → 0, deaths counter
unchanged); an episode with no DB request must equal its REF episode exactly, one with a request must equal it up to the first request. More
than 5 % mismatches = integrity failure.

**CP2 = final.** **SUPPORTED** iff D ≥ **+60** of 552 AND R ≥ **1.08** AND every clear genuine AND the lowest-seed DB clear of each row with a clear
replays digest-equal. **FALSIFIED** iff D ≤ +15 OR R < 1.02. Else INDETERMINATE.
**Row claims (separate; CP1 and CP2 together):** DB holds a row iff its D ≥ +10 % of the row's pairs AND its ratio ≥ 1.03. **S6E first capability** iff
≥ 3/48 genuine on 185200–185215.

**Power** (supervisor's stock model): all rescues work → CP1 ≈ +59, CP2 ≈ +196; half → ≈ +33, ≈ +105. It ignores that later hits may come in
harder phases.

**Mechanism check (report):** hits, accepted / refused death-bombs, share saved; real life losses per episode and the share with stock > 0; frames
to the next hit; Bombs by source; per-lineage clears; anything that looks like abuse (chains of death-bombs in one spot).

**Limits (disclosed in advance).** H150 was formed on committed episodes that include the REF seeds, whose outcomes are known; only S5E / S5N /
S6E are fully new. The rule reacts in 1 frame; a human needs up to the whole window. Three lineages share seeds. One model family.

**Budget:** ≤ 17M decisions, hard 20M. A shard's stop = min(its own worst case, its equal share of what is left). An episode cut by a stop makes the
checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped). A job that dies before
playing any episode is relaunched unchanged. Jobs ≤ 330 min.
**Fallback:** FALSIFIED → lives are not what limits these rows; write down where the next hit comes from.

## Step 0 checks — PASS (70,034 decisions ≤ 200,000; local 2 cores, pinned math env; library 24390655…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the model gates OK. REF recount (M145): 51 / 39 / 79 / 32 of 96 genuine, as briefed. Seed blocks free; the paired seeds are held only by
  files of the tasks excused by name.
- **The layer disabled is the old stack exactly:** S3H 48600 / 169200 equals the committed M145 episode on every field; the disabled layer logged
  three windows with two Bombs in stock, i.e. it would have acted three times.
- **Two DB pipelines (48600; plumbing only, not counted), two accepted death-bombs each:** S2H 185990 (2 → 0, 2 → 0) and S5N 185991 (2 → 0, 3 → 1). Every one
  confirmed natively, player alive, deaths counter unchanged, no refusal. Open-loop replays digest-equal 2/2.
- **Real life losses with a Bomb in stock, REF rows (M145, 96 episodes each):** S3H 130/222 = 59 %, S4H 161/236 = 68 %, S4N 106/132 = 80 %, S3L 137/252 = 54 %.
  These equal the brief's numbers. Over all 3,964 committed M140–M147 episodes (every arm, val and dev included): S2H 96 %, S2L 91 %, S4N 77 %, S4H 63 %,
  S3H 63 %, S4L 56 %, S3L 54 %, S5N 51 %, S5E 49 %, S6E 38 %; 224 accidental death-bombs, all of which left the player alive. The brief's table (126) uses a smaller set of
  episodes.
- **The 7 requests refused inside the window, in 6 episodes:** five are in attack index 6 of Stage 3 Hard, the boss's extra spell, where the game forbids
  Bombs (`player_bomb` in `src/player.c`). The DB rule never asks there, because the skill mask excludes it. The other two (one episode, S3L 48600 / 180215) have a
  different cause: **the Bomb key was already held.** The simulator starts a Bomb only on a new key press, and the M98 rule had been asking at every
  decision since a refused request during the respawn, so the key was never released. This blocks Bombs in 27 of the 3,964 episodes and covers one hit. The DB
  rule stays as briefed (no release-and-press-again step); refused requests are listed with that flag.

## Preregistration

**T-20261128-488**, pushed before any counted episode. Specs m150-cp1-20261216-a … -d (3 shards each), one job_id.

## CP1 — PASS (unambiguous) → self-continue to CP2

Runs **49714962380 / 49714988231 / 49715014153 / 49715039886** (12 shards, 38–65 min; Intel and AMD); 192/192 rc 0, nothing cut; **3,039,748 decisions**.
`collect` → `cp1.json`; `recompute` reproduced; a separate raw recount (no driver import) gives the same clears, values, D and R. All 171 DB clears genuine.
Measurement **T-20261128-492**.

**D = +67 of 192 (bar +24; 171 vs 104), R = 1.2410 (bar 1.08).** Pairing: 0 mismatches of 192 (44 episodes without a request are identical to REF on every
field; 148 are identical up to the first request).

| Row (48 pairs) | REF clears (48500 / 48600 / 48700) | DB clears | D | Mean value REF → DB (ratio) | Seed-paired DB-only / REF-only | Real life losses REF → DB | …with a Bomb in stock |
|---|---|---|---|---|---|---|---|
| S3H | 25 (8 / 10 / 7) | **42** (14 / 16 / 12) | +17 | 14,667 → 19,015 (1.296) | 19 / 2 | 113 → 89 | 69 → **0** |
| S4H | 21 (8 / 6 / 7) | **47** (16 / 15 / 16) | +26 | 15,364 → 19,873 (1.293) | 27 / 1 | 114 → 70 | 72 → **0** |
| S4N | 39 (13 / 13 / 13) | **48** (16 / 16 / 16) | +9 | 18,741 → 20,000 (1.067) | 9 / 0 | 68 → 37 | 56 → **0** |
| S3L | 19 (7 / 10 / 2) | **34** (14 / 13 / 7) | +15 | 13,438 → 17,565 (1.307) | 16 / 1 | 122 → 107 | 64 → **0** |

**Mechanism.**
- 259 death-bombs requested by the rule, **259 accepted, 0 refused**, every one confirmed natively with the expected stock cost and an unchanged deaths counter. With the
  accidental ones, 271 of 574 hits are saved.
- **No real life loss is left with a Bomb in stock** (0 of 303; REF 261 of 417). Every remaining loss comes with an empty stock.
- Hits rise (438 → 574) because the episodes last longer; real life losses per episode fall on every row (S4H 2.38 → 1.46, S4N 1.42 → 0.77, S3H 2.35 → 1.85, S3L 2.54 → 2.23).
- **Nothing looks like abuse:** no hit within 150 frames after a saved one; median 1,672–3,780 frames to the next hit; at most 5 DB Bombs in one episode.
- All three lineages gain on all four rows. The gain is close to the supervisor's model for "all rescues work" (≈ +59).

Report only: seed-cluster bootstrap 95 % interval of D +56 to +79. The REF seeds were known when H150 was formed (disclosed above); CP2 has three rows on fully new seeds.

**CP2 launch check:** used 3,109,782; stop = min(own worst case, equal share 925,559) per shard; worst total 19,935,049 ≤ 20M. M148 is final (T-20261128-489, the comb fork
stays on), so its COMB episodes may now serve as REF for S2L / S2H / S4L.
