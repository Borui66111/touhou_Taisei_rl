# M5 — laser coverage survey (brief 2026-11-29, task M5)

Preregistration: ledger `T-20261128-74` (commit c6ef3a3). Result: `T-20261128-75`.
Driver: `research/rsi/m5_laser_coverage.py survey`, E2 risk teacher, deterministic, one process
per episode, rebuilt simulator (library sha256 f6734458…).

**Outcome: no laser in any surveyed episode. The render-vs-export check was NOT EXECUTED (no
laser frame exists to check). M5's acceptance criterion is not met.**

| episode | stage | difficulty | seed | decisions | alive frames | deaths | end | frames with lasers |
|---|---|---|---|---:|---:|---:|---|---:|
| A1 | 1 | Easy | 42159 | 10,000 | 9,858 | 2 | 10k timeout | 0 |
| A2 | 1 | Easy | 42167 | 10,000 | 9,858 | 2 | 10k timeout | 0 |
| B1 | 1 | Normal | 42152 | 4,652 | 4,452 | 3 | game over | 0 |
| B2 | 2 | Easy | 42152 | 4,171 | 3,971 | 3 | game over | 0 |

A1/A2 alive frames equal T-66's teacher values for these seeds (9858, 9858). Total 28,823
decisions (budget 60k); every job rc 0, ≤ 10 s each. `*.lasers.jsonl.gz` logs the sim's raw
laser export on all 28,827 observations (laser_count = 0 throughout); `*.tsr` are the replays.

Source-level context (static reading of public Taisei 5668c41b, NOT measured): laser-spawning
code in stages 1–2 exists only in Stage 1 "Snow Halation" (added to Cirno's boss only when
difficulty > Normal) and Stage 2's extra spell "Monty Hall Danmaku" (after all of Hina's
attacks). Stage 3's timeline (non-boss) and several Stage 3/4 spells spawn lasers. So Stage 1
Easy/Normal contains no lasers by construction (F1 is structural, not a coverage gap of the
teacher), and Stage 2 Easy only at the very end of the boss. A direct entry point is spell
practice: stage id 0x8000 | 12 | (1 << 8) = 0x810C would be Snow Halation (Hard) per
stageinfo.c (derived, untested in the sim).

The tooling for the render check was validated before preregistration on M3's committed teacher
replay (probe frames 1–301 reproduce the committed trace at the unique offset 0).
