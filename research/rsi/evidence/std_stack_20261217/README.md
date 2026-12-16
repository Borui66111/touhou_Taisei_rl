# std_stack — the standard stack as one module (lane A, brief 2026-12-17 §0)

`research/rsi/std_stack.py` installs M150's death-bomb rule, M152's HOLD1 and M156's LIFE5 in one episode process on top of SHORT-143 in the M121 ARM stack. Each layer has
its own switch. It holds no rule of its own and copies none: it calls the installers of the pinned drivers in the order in which those drivers call them.

| Switch | Layer | Off means |
|---|---|---|
| `db` | `m150_death_bomb.install_db` | the layer only logs |
| `hold1` | `m152_hold_bombs.install_hold` (arm HOLD1) | arm REF: the layer only logs |
| `life5` | `m156_life5.install_life5` | the layer only logs |

All three records are always written, so two switch sets can be compared decision by decision. `attach()` runs the three drivers' own record checks (fail closed), `view()` gives the
pinned reports an episode without its cancelled requests, `compare()` checks an episode against a committed one.

**How to use it:** import it before the driver's own `bind()`; in the child, after the seed gate, call `std.install(stage, prefix, db=…, hold1=…, life5=…)`, then any further layer,
then `m98.cmd_episode(argv)`. `m158_hold_life5.py` is the example.

## Identity test — PASS (32,399 decisions)

Every switch set that has been played before must equal its committed episode on every field (report, trace, shield rows, Bombs, learned decisions, stage, comb record) and on every
layer record that the committed episode has. The episodes were chosen by a fixed rule, not by hand: the shortest committed episode made on an Intel runner (this host is Intel, like for
like) in which the rule under test acts. `find_identities` recomputes that choice in the check.

| Switches | Committed episode | Decisions | Rule acted | Equal |
|---|---|---|---|---|
| DB | M150 S3H 48700 / 169221 | 9,329 | 2 death-bomb requests | 21 of 21 fields |
| DB + HOLD1 | M152 S5N 48700 / 185106 | 11,510 | 3 requests cancelled | 22 of 22 fields |
| DB + LIFE5 | M156 S5L 48700 / 186207 | 11,560 | 245 actions changed, life collected | 22 of 22 fields |

In `check.json`, `actions_changed_by_life5` counts what the layer changed, or, with the switch off, what it would have changed.

Committed seeds only, nothing counted, no ledger event of its own (M158's preregistration cites it). The combination DB + HOLD1 + LIFE5 itself has no committed episode to compare with; M158's
step 0 plays and replays it.

Environment: library 73f38c8e… (validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU, Python 3.13.18, Intel(R) Xeon(R) Processor @ 2.10GHz; ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT,
ONEDNN_MAX_CPU_ISA=SSE41.
