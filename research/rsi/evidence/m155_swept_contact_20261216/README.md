# M155 — Give the shield the game's own contact test (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261216-g.md`, lane A 1 (supervisor Cycle 111). LONG, run 1 of ≤ 3. Files: fork `research/rsi/tti_fork_swept.py`, driver
`m155_swept_contact.py` (thin wrapper over the pinned `m150_death_bomb.py` 3cf50043, `m121_combined_fork.py` 4c46d14c and `tti_fork_comb.py` 6711c4e3),
step-0 measurement `m155_contact_check.py`, tests `test_m155_swept_contact.py` (28).

**Why.** The shield predicts contact only at each frame's end point. The game tests the whole segment the bullet sweeps, relative to the player, between two
frames. A fast bullet can therefore jump over the player between frames: the game scores a hit, and our shield saw nothing. Enemy bodies are not modelled at
all. From the committed anatomies of M124 + M128 the supervisor counted 58 of 137 life losses (42 %) from these two blind spots.

**H155:** in the DB stack, testing contact on the swept segment (and adding enemy bodies) lowers hits and raises genuine clears on the weak rows.

## What the game tests (Taisei 5668c41b, the locked upstream commit)

`src/projectile.c`, `calc_projectile_collision`:

```c
if(p->flags & PFLAG_NOCOLLISION) { goto skip_collision; }
if(p->type == PROJ_ENEMY) {
    Ellipse e_proj = { .axes = p->collision_size, .angle = p->angle + M_PI/2 };
    LineSegment seg = { .a = global.plr.pos - global.plr.velocity - p->prevpos, .b = global.plr.pos - p->pos };
    ...
    if(lineseg_ellipse_intersect(seg, e_proj)) { /* hit */ }
```

- `global.plr.velocity` is the player's displacement in this frame (`player_move`: `velocity = pos - lastpos`), so `seg` runs from (player − bullet) at the
  previous frame to (player − bullet) at this frame.
- **There is no special case for very long segments at this commit.** The brief expected one. The `seglen2 > 30 * 30` branch sits inside `#ifdef DEBUG` and only
  writes a log line. So none is implemented.
- `src/util/geometry.c`, `lineseg_ellipse_intersect`: a bounding-box test (a necessary condition), then rotate by −angle, scale the second axis by
  `axes.x / axes.y`, and compare the distance from the origin to the segment with `axes.x * 0.5` (≤).
- `src/enemy.c`, `process_enemies`: `hurt_radius > 0 && cabs(enemy->pos - global.plr.pos) < hurt_radius` (0 with `EFLAG_NO_HURT`). End of frame only, not swept.
- `src/boss.c`, `process_boss`: `boss_is_player_collision_active(boss) && cabs(boss->pos - global.plr.pos) < BOSS_HURT_RADIUS` (16). So the boss's body does hurt,
  while an attack that is not a Move is active.
- Order within a frame (`src/stage.c`): input, boss, enemies, projectiles, items, lasers.

## Arms

SHORT-143, three lineages, M121 ARM stack, death-bomb rule on in all of them. Fixed before any episode; no margin, no tuning, no third variant.

| Arm | The shield's 18 predicted first-hit frames |
|---|---|
| **REF** | the combined fork (M150's DB arm, unchanged) |
| **SWEPT** | + every enemy projectile's contact on the segment between two frames, t = 0 being the current snapshot, under both position models (fd2 and the exported velocity) |
| **SWEPT+BODY** | SWEPT + enemy bodies and the boss's body: exported position and hurt radius (boss 16), moved at the displacement seen between the last two frames, the game's point test |

- Lasers and telegraphs are the combined fork's. The swept set contains every end-point contact, so no predicted hit ever moves later.
- The policy's input vector keeps its old time-to-impact values. Only the shield and the M98 Bomb rule, which reads the shield's row, change.
- Choices the brief leaves open, fixed here: a body not seen one frame earlier moves at its exported velocity; the boss counts as a hazard only while the
  exported state shows a non-Move attack that has not ended, from that attack's start frame on; a projectile with `PFLAG_NOCOLLISION` stays a hazard, as in the
  old forks, because the flag may be lifted later.
- The fork reads the exported snapshots so far and nothing else (AST test). At each hit the episode child also names the killer from the snapshots before and
  after the step. That is measurement only; no layer reads it.
- Every decision also evaluates the old fork in the same state. `changed` lists the decisions at which the movement or the M98 rule's Bomb differs.

| Row | Cap | CP1 seeds (SWEPT + SWEPT+BODY) | CP1 REF (committed M150 DB episodes) | CP2 seeds (**new**; chosen arm + REF) |
|---|---|---|---|---|
| S3L | 20k | 180200–180215 | M150 CP1: 34 / 48 | 178500–178515 |
| S4L | 20k | 175200–175215 | M150 CP2: 37 / 48 | 178520–178535 |
| S5N | 30k | 185100–185115 | M150 CP2: 28 / 48 | 178540–178555 |
| S6E | 30k | 185200–185215 | M150 CP2: 12 / 48 | 178560–178575 |
| S5H | 30k | — | — | 178600–178615 |

CP1 = 192 pairs per arm, 384 episodes (12 shards of 32). CP2 = 240 pairs, 480 episodes (15 shards of 32). Pipelines 175940 / 175941. No dev seed, no sealed
seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = arm − REF genuine clears. R = mean over the rows of the mean-value ratio.

**CP1 = choice of the arm.** Chosen arm = the higher D (tie → higher R → SWEPT). **PASS → self-continue:** chosen arm D ≥ **+16** of 192 AND R ≥ **1.04** AND every
clear genuine. **FALSIFIED (final):** both arms D ≤ 0. Anything else, or an integrity failure → stop this task.

**Integrity.** An episode equals its REF episode up to the first decision at which the arm's shield or Bomb output differs from the old fork's; more than
5 % mismatches = failure. M150's check on accepted death-bombs is kept.

**CP2 = final (new seeds, chosen arm and REF).** **SUPPORTED** iff D ≥ **+20** of 240 AND R ≥ **1.04** AND every clear genuine AND the lowest-seed clear of the chosen
arm on each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE. **Row claims (separate, CP2 only):** D ≥ +10 % of the
row's pairs AND ratio ≥ 1.03.
**Consequence, fixed now:** SUPPORTED → the chosen fork is the shield of the standard stack, and the next training task uses it for the shield labels and the TTI
inputs. **Fallback:** FALSIFIED with a passed step-0 gate → the remaining hits are not avoidable with this action rule even when seen; then the lever is earlier
positioning (training).

**Mechanism check (report):** hits and real life losses per episode, by killer kind; overrides and fallbacks; proactive Bombs per episode (more alarms mean more
Bombs: does that eat the gain?); per-lineage clears.

**Limits (disclosed in advance).** The hypothesis comes from M124 / M128 (S5E, S6E, an older policy). REF outcomes on the CP1 seeds are known. Choosing between two
arms inflates CP1; CP2 is the test. Lineages share seeds. Committed REF episodes of CP1 have no killer record; killer kinds for REF come from the 24 replays below
and from CP2. M152 may change the Bomb policy in parallel, so a combination needs its own check.

**Budget:** ≤ 17.5M decisions, hard 20M. A shard's stop = min(its own worst case, its equal share of what is left). An episode cut by a stop makes the checkpoint
INCOMPLETE. A crashed episode follows T-20261128-470. A job that dies before playing any episode is relaunched unchanged. Jobs ≤ 330 min.

## Step 0 checks — PASS (711,176 decisions, everything counted; library a9a778ae…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

**Step-0 budget: over the brief's 700,000 by 11,176, written reason.** The corrected contact reading needed a second replay of the six S6E episodes (151,737 decisions), which the brief
allows but does not budget for. I raised this one line to 750,000; the task's budget, hard stop and criteria are unchanged.

Pins and model gates OK. REF recount 34 / 37 / 28 / 12 of 48 = 111 of 192, as briefed. Seed blocks free; the paired seeds are held only by files of the tasks excused by
name.

### (a) Is the contact model right? — PASS on attempt 2

24 committed M150 DB episodes (two lowest seeds × three lineages on S3L, S4L, S5N, S6E) re-simulated open loop; 24/24 digest-equal, hits at the committed steps.

| Row | Hits | Projectile, end point | Projectile, **swept only** | Body | Laser | Unknown |
|---|---|---|---|---|---|---|
| S3L | 19 | 2 | 14 | 2 | 1 | 0 |
| S4L | 19 | 1 | 15 | 1 | 2 | 0 |
| S5N | 27 | 1 | 13 | 1 | 12 | 0 |
| S6E | 25 | 3 | 11 | 2 | 9 | 0 |
| **All** | 90 | 7 | 53 | 6 | 24 | 0 |

- **Gate:** swept + body + laser explain **90 of 90 hits (100 %, bar 90 %)**. Swept contacts of a vulnerable player without a hit: **0** in 373,031 vulnerable frames, against
  60 projectile hits (bar 1 per 10).
- **59 of 90 hits (66 %) come from contacts the old shield cannot see by construction** (swept only, or a body). Of the 60 projectile hits it is 53 (88 %).
- **Attempt 1 failed, and the reading was corrected once from the source, as the brief allows.** It explained all 90 hits too, but counted 87 swept contacts without a hit,
  all on S6E. I had taken the tested position of a surviving bullet from the exported `previous_position` after the step. Two Stage 6 scripts overwrite position and
  previous position later in the same frame (`stages/stage6/spells/toe.c:192`, wrap-around with the comment "don't lerp"; `ricci.c:222` and `252`). The tested position
  is now position + velocity of the snapshot before, which is what `move_update` computes. On the other 18 replays both readings agree to 0.0 px, so only S6E was replayed
  again. Files of attempt 1: `checks/contact_attempt1/`.
- Not part of the gate: the body test flags the boss twice without a hit (S5N 48500 / 185101, steps 2,922–2,923). Likely cause, not checked: the
  measurement ignores an attack's start delay (the fork does not).

### (b) What do the forks see before a hit? (report only; chooses nothing)

Hits predicted d decisions before they happen. "Held": the executed action held, first predicted hit ≤ d + 2. "Path": a hit predicted on the positions the player really took.

| d | Held: old | Held: SWEPT | Held: SWEPT+BODY | Path: old | Path: SWEPT | Path: SWEPT+BODY |
|---|---|---|---|---|---|---|
| 1 | 14 / 90 | 62 / 90 | 67 / 90 | 10 / 90 | 59 / 90 | 65 / 90 |
| 5 | 9 / 90 | 31 / 90 | 34 / 90 | 11 / 90 | 47 / 90 | 53 / 90 |
| 15 | 6 / 90 | 17 / 90 | 19 / 90 | 20 / 90 | 50 / 90 | 56 / 90 |

Alarms (a hit predicted within 30 frames for the policy's own action) per 1,000 alive decisions:

| Row | Old | SWEPT | SWEPT+BODY | New with SWEPT | New with SWEPT+BODY |
|---|---|---|---|---|---|
| S3L | 58.76 | 62.54 | 63.28 | 3.79 | 4.53 |
| S4L | 63.34 | 70.99 | 71.37 | 7.65 | 8.03 |
| S5N | 94.04 | 129.6 | 130.15 | 35.56 | 36.11 |
| S6E | 86.58 | 93.4 | 93.47 | 6.82 | 6.9 |

- One frame before the hit the old fork warns in 14 of 90 cases, SWEPT in 62, SWEPT+BODY in 67. Five frames before, 9 / 31 / 34: most new warnings still come late.
- S5N gets by far the most new alarms (35.56 per 1,000). They can trigger overrides and proactive Bombs.
- These are episodes the old shield played, so hits it saw coming were mostly dodged and are not in the sample.
- Known weakness of the SWEPT arms, left as briefed: after a Stage 6 wrap-around the fd2 position model sees one huge displacement, and the swept test then sweeps across the field for
  one or two frames. That can give false alarms on S6E; I did not count them separately.

### (c) Plumbing

- Layer disabled = the committed M150 episode S3L 48600 / 180201 (made on an Intel runner; this host is Intel) on every field, including the comb and death-bomb records.
- Pipelines (48600; plumbing only, not counted): S3L 175940 (swept; 15,488 decisions, 100 changed outputs, cleared); S6E 175941 (body; 29,584 decisions, 324 changed outputs, cleared). Open-loop replays digest-equal 2/2.
- **The swept test was rewritten after the pipelines had run, for speed only.** It now evaluates only (action, frame, bullet) triples that can touch. Proof that nothing else
  changed: unit test against the dense evaluation bit for bit, and the S3L pipeline played once more: all 22 compared fields equal (`checks/fast_check.json`), 762 s
  instead of 1,143 s. The S6E pipeline ran with the dense version. The counted episodes use the version named in `fast_check.json` (`tti_fork_swept.py` 1cef4bff…).
- Unit tests: a fast bullet that jumps over the player, tangent contact, zero relative motion = the end-point test, 4,000 random segments against a line-by-line port of
  `geometry.c`, and the sparse evaluation against the dense one.

## Preregistration

**T-20261128-509**, pushed before any counted episode. Specs m155-cp1-20261216-a … -d (3 shards each), one job_id, stop per shard = its own worst case.

## CP1 — PASS, unambiguous, for SWEPT+BODY (`body`)

Runs 49814470705 / 49814485569 / 49814494014 / 49814509010 (12 shards; 384/384 episodes rc 0; 7,394,107 decisions; 106–207 min per shard). Genuine clears of 48; REF = the committed M150 DB episodes.

| Row | REF | SWEPT (ratio) | **SWEPT+BODY (ratio)** | SWEPT+BODY per lineage 48500 / 48600 / 48700 (REF) | SWEPT+BODY-only / REF-only |
|---|---|---|---|---|---|
| S3L | 34 | 48 (1.139) | **47 (1.129)** | 15 / 16 / 16 (14 / 13 / 7) | 14 / 1 |
| S4L | 37 | 48 (1.068) | **48 (1.068)** | 16 / 16 / 16 (13 / 13 / 11) | 11 / 0 |
| S5N | 28 | 31 (1.048) | **36 (1.109)** | 9 / 12 / 15 (9 / 9 / 10) | 13 / 5 |
| S6E | 12 | 11 (1.028) | **16 (1.064)** | 1 / 12 / 3 (1 / 8 / 3) | 10 / 6 |
| **All (192)** | 111 | 138: D +27, R 1.0706 | **147: D +36 (bar +16), R 1.0925 (bar 1.04)** | 41 / 56 / 50 (37 / 43 / 31) | 48 / 12 |

- All clears genuine; 0 pairing mismatches of 384; every accepted death-bomb confirmed; `recompute` and a separate raw recount reproduce the table. Seed bootstrap of D (report only): +22 to +50.
- **Mechanism, as hypothesised: fewer hits.** Per 192 episodes:

  | | Hits | Saved by a death-bomb | Real life losses | Proactive Bombs | Overrides per 1,000 decisions |
  |---|---|---|---|---|---|
  | REF | 783 | 321 | 462 | 1,067 | 77.2 |
  | SWEPT | 502 | 116 | 386 | 1,231 | 91.2 |
  | SWEPT+BODY | **471** (−40 %) | 98 | **373** (−19 %) | 1,254 | 92.3 |

  Real life losses fall less than hits, because the extra alarms spend more Bombs early (683 M98-rule Bombs that the old fork would not have asked for), and fewer are left for death-bombs.
- **What still hits** (SWEPT+BODY, 471 hits): lasers 251, projectiles at a frame's end point 186, swept-only projectiles 34, bodies **0** (SWEPT alone: 48 body hits). In step 0 swept-only contacts were 53 of 90 hits. Of the 373 real
  losses, end-point projectiles cause 185 and lasers 158.
- **The gain sits on S3L and S4L**, where both arms now clear almost everything (SWEPT 96 of 96, SWEPT+BODY 95 of 96). On S5N and S6E it is smaller and less certain: 18 and 16 pairs decide there.
- The choice between two arms inflates D; CP2 on new seeds decides. One S3L loss came with a Bomb in stock (the window did not allow one).

**Self-continue as preregistered:** CP2 = SWEPT+BODY and REF on new seeds, 480 episodes, 15 shards.

CP2 specs m155-cp2-20261216-a … -e (3 shards each), stop per shard 784,309 (equal share of the hard budget). Runs 49881075803 / 49881104376 / 49881135058 / 49881167697 / 49881191988. Nothing is left to launch
before the verdict.

## CP2 = final — H155 **SUPPORTED** for SWEPT+BODY (new seeds)

15 shards, 480/480 episodes rc 0, 91–159 min per shard; 8,676,609 decisions + 96,666 for the replays. Genuine clears of 48; REF (the DB stack with the old shield) was played on the same new seeds.

| Row | REF | **SWEPT+BODY** | Value ratio | Per lineage 48500 / 48600 / 48700 (REF) | Arm-only / REF-only | Row claim (D ≥ 4.8, ratio ≥ 1.03) |
|---|---|---|---|---|---|---|
| S3L | 34 | **45** | 1.095 | 13 / 16 / 16 (12 / 11 / 11) | 13 / 2 | holds |
| S4L | 36 | **47** | 1.087 | 15 / 16 / 16 (10 / 13 / 13) | 11 / 0 | holds |
| S5N | 20 | **33** | 1.193 | 8 / 12 / 13 (4 / 13 / 3) | 18 / 5 | holds |
| S6E | 6 | **11** | 1.076 | 1 / 8 / 2 (0 / 4 / 2) | 9 / 4 | holds (D +5, just over the bar) |
| S5H | 5 | **10** | 1.195 | 1 / 5 / 4 (1 / 0 / 4) | 9 / 4 | holds (D +5, just over the bar) |
| **All (240)** | 101 | **146** | **R 1.1291** (bar 1.04) | 38 / 57 / 51 (27 / 41 / 33) | 60 / 15 | **D +45** (bar +20) |

- All clears genuine; 0 pairing mismatches of 240; every accepted death-bomb confirmed; the lowest-seed clear of each row replays digest-equal (5/5). `recompute` and a separate raw recount reproduce the table.
  Seed bootstrap of D (report only): +31 to +60.
- **Mechanism: fewer hits, as hypothesised.** Per 240 episodes, REF → SWEPT+BODY: hits 1,004 → **626** (−38 %), real life losses 605 → **505** (−17 %), hits saved by a death-bomb 399 → 121, proactive Bombs 1,365 → 1,660.

  | Hits by killer | Swept only | End point | Laser | Body | Unknown |
  |---|---|---|---|---|---|
  | REF | **558** | 90 | 308 | 47 | 1 |
  | SWEPT+BODY | **41** | 223 | 362 | 0 | 0 |

  Swept-only contacts were 56 % of REF's hits and are almost gone. End-point and laser hits rise, partly because the arm lives longer (4.48M v 4.20M decisions) and partly because avoiding one hazard leads into another.
- **What is left is lasers** (362 of 626 hits, 247 of 505 real losses), above all on S5N, S5H and S6E (338 of 465). That is M160's question.
- **Consequence, fixed before the test:** SWEPT+BODY is the shield of the standard stack from now on.
- **Limits:** three lineages share 16 seeds per row; S6E and S5H hold by 0.2 clears; LIFE5, HOLD1 and the 40k cap are not part of this comparison. Total 16,878,558 of 17.5M decisions, 3 of ≤ 3 runs.
