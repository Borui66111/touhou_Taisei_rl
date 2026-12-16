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

## CP2 = final — H150 SUPPORTED

Runs **49735582845 / 49735602684 / 49735621131 / 49735642404 / 49735661800 / 49735682324** (18 shards, 78–141 min; Intel and AMD); 695 of 696 episodes rc 0, nothing cut, plus one
crash re-run (below); **11,642,148 decisions**. `collect` → `cp2.json`; `recompute` reproduced; a separate raw recount (no driver import, without the re-run episode) gives the same numbers on
the other 551 pairs. All 677 reported clears genuine (DB 449, REF 228), stage and difficulty right at every state. The lowest-seed DB clear of each of the ten rows replays digest-equal (10/10,
172,864 decisions). Measurement **T-20261128-497**, result **T-20261128-498**.

**D = +221 of 552 (bar +60; 449 vs 228), R = 1.3288 (bar 1.08).**

| Row (pairs) | REF clears (48500 / 48600 / 48700) | DB clears | D | Mean value REF → DB (ratio) | Seed-paired DB-only / REF-only | Real life losses REF → DB | …with a Bomb in stock | Row claim (CP1 + CP2) |
|---|---|---|---|---|---|---|---|---|
| S2H (72) | 42 (16 / 13 / 13) | **72** (24 / 24 / 24) | +30 | 15,424 → 20,000 (1.297) | 30 / 0 | 149 → 57 | 140 → 0 | +30 of 72, 1.297: **DB holds** |
| S2L (72) | 29 (14 / 7 / 8) | **70** (22 / 24 / 24) | +41 | 12,781 → 19,771 (1.547) | 41 / 0 | 176 → 101 | 148 → 0 | +41 of 72, 1.547: **DB holds** |
| S3H (48) | 26 (9 / 10 / 7) | **44** (15 / 16 / 13) | +18 | 15,389 → 19,327 (1.256) | 18 / 0 | 109 → 83 | 61 → 1 | +35 of 96, 1.276: **DB holds** |
| S3L (48) | 13 (5 / 4 / 4) | **33** (7 / 14 / 12) | +20 | 11,843 → 17,922 (1.513) | 22 / 2 | 130 → 110 | 73 → 0 | +35 of 96, 1.404: **DB holds** |
| S4H (48) | 18 (8 / 6 / 4) | **46** (15 / 15 / 16) | +28 | 15,010 → 19,809 (1.320) | 28 / 0 | 122 → 72 | 89 → 0 | +54 of 96, 1.306: **DB holds** |
| S4L (72) | 27 (10 / 10 / 7) | **54** (17 / 19 / 18) | +27 | 14,230 → 18,588 (1.306) | 30 / 3 | 192 → 157 | 106 → 0 | +27 of 72, 1.306: **DB holds** |
| S4N (48) | 40 (15 / 10 / 15) | **48** (16 / 16 / 16) | +8 | 18,795 → 20,000 (1.064) | 8 / 0 | 64 → 32 | 50 → 0 | +17 of 96, 1.066: **DB holds** |
| S5E (48, 30k, new seeds) | 24 (4 / 12 / 8) | **42** (12 / 15 / 15) | +18 | 22,180 → 28,292 (1.276) | 20 / 2 | 124 → 92 | 59 → 0 | +18 of 48, 1.276: **DB holds** |
| S5N (48, 30k, new seeds) | 7 (3 / 1 / 3) | **28** (9 / 9 / 10) | +21 | 14,808 → 23,797 (1.607) | 21 / 0 | 145 → 120 | 73 → 0 | +21 of 48, 1.607: **DB holds** |
| S6E (48, 30k, new seeds) | 2 (1 / 1 / 0) | **12** (1 / 8 / 3) | +10 | 24,079 → 26,541 (1.102) | 10 / 0 | 140 → 130 | 49 → 0 | +10 of 48, 1.102: **DB holds** |

**S6E first capability: SUPPORTED, 12/48 genuine (bar 3).** Eight of the twelve are lineage 48600's; 48500 clears one.

**Reading.**
- **The gain is large, on every row, and in both kinds of seeds.** On the three rows with fully new seeds alone it is +49 of 144 (82 vs 33). Pooled seed-paired 228 / 7.
- **Mechanism as intended.** 883 death-bombs requested, **883 accepted, none refused**, each confirmed natively with the expected stock cost and an unchanged deaths counter. With the accidental
  ones, 916 of 1,870 hits are saved. Real life losses 1,351 → 954; those with a Bomb in stock 848 → **1**. That one (48600 / 169221, cleared) is in the S3H boss's extra spell, where the game forbids Bombs.
- **Nothing looks like abuse.** No hit within 150 frames after a saved one; median 1,687–4,062 frames to the next hit; at most 5 DB Bombs in one episode.
- **What still limits the weak rows is an empty stock.** Every other remaining life loss (953 of 954) comes with no Bomb left. S3L (33/48), S5N (28/48), S4L (54/72) and S6E (12/48) have room left.
- The supervisor's model for "all rescues work" predicted ≈ +196; the result is slightly above it.

**Pairing: 2 mismatches of 552 (0.4 %, limit 5 %), cause found.** S4H 48700 / 169324 and S5N 48600 / 185100 differ from REF before the first request, at decisions 2,135 and 9,428. In both the policy picks
another movement (4 instead of 6) at a single decision, and in both DB ran on Intel and REF on AMD. Over CP1 and CP2 it happens in 2 of 366 cross-vendor pairs and in 0 of 377 same-vendor pairs. So
deterministic **evaluation is not fully vendor-independent** either, despite the pinned math env. Without the two pairs D is +220 of 550.

**Crash (preregistered rule T-20261128-470).** S4H 48600 / 169318 (DB) died in shard 0 after 9.3 s, rc −4, at Taisei's `resource/resource.c:931` assertion `!thread_current_is_main()` while the stage was
loading, before any decision was recorded. Re-run once, unchanged, locally, before any CP2 outcome was read: 15,280 decisions, cleared with 3 deaths. `crash_rerun/`. Counted as not cleared instead, D would be
+220.

**Limits.** H150 was formed on committed episodes that include the M145 REF seeds (S3H, S4H, S4N, S3L). The M148 REF episodes (S2L, S2H, S4L) were not read when it was formed, but they existed; only the S5E / S5N / S6E seeds are fully new. The rule reacts in one frame, faster than a human. Three lineages share seeds; one
model family; 20k / 30k frame caps. The comparison says nothing about a death-bomb rule in other stacks. The new code has not been audited.

**Decisions, final:** step 0 70,034 + CP1 3,039,748 + CP2 11,642,148 (the crash charged at its worst case) + re-run 15,280 + replays 172,864 = **14,940,074** (≤ 17M; hard 20M). 1 of ≤ 2 runs.
Report only: seed-cluster bootstrap 95 % interval of D +199 to +244.
