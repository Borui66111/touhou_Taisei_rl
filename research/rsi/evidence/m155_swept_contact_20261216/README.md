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

