# M159 — Take the Stage 6 life, and stop cutting Stage 6 games short (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217.md`, lane B 3 (supervisor Cycle 114). Files: rule `research/rsi/aim_layer.py` (pure), driver `m159_stage6_life.py` (thin wrapper over lane A's pinned
`std_stack.py` fe281b1c), cap helper `cap40.py`, cap check `m159_cap_check.py`, diagnosis `m159_boss_alignment.py`; tests `test_m159_stage6_life.py` (16), `test_m159_cap_check.py` (8).

**H159.** Standing under the first big fairy of Stage 6 until it dies, then taking the life it drops, raises genuine Stage 6 clears. **Status: the rule failed its mechanism gate (below), so H159 is
not tested.** What is played instead is the brief's fallback: the standard stack alone at a 40,000-frame cap.

## Cap

Stage 6 is played to **40,000** frames (was 30,000; the cap is ours, not the game's). Nothing the policy, the shield or a rule reads depends on the cap. Every table also gives the clears by frame 30,000.

## Rule AIM (fixed before any episode; readings of the brief in the docstring)

Active while the player is alive, no boss is active, no LIFE item is on screen, and a damageable enemy with max HP ≥ 20,000 is on screen at least 100 px above the player. Among the unmasked actions for
which the shield predicts no hit within 30 frames: the one whose next position is nearest to (enemy x, 500), never above y = 430. Silent if the shield predicts a hit within 30 frames for the policy's
own action. AIMB (one Bomb) was allowed only if AIM failed the gate on collection alone.

## Step 0

**Seeds:** 188000–188015, 188100–188115, 188200–188215, 188300–188323, 187510–187519 scanned free.

### (a) Cap check — 20 of the 21 episodes cut at frame 30,000 were about to clear (report only)

The 21 committed Stage 6 episodes alive at frame 30,000 were played again from the start with the 40,000 cap (run 49862401437, 3 shards, rc 0; 641,013 decisions; library validate PASS). **All 21 are
identical to the committed episode up to frame 30,000** (trace, shield rows, Bombs, hits; 11 of them on another CPU vendor), so they are true continuations.

| Committed row | Alive at 30,000 | Cleared later (all genuine) | Clear frames | Clears of 48: at 30k → at 40k |
|---|---|---|---|---|
| S6E, HOLD1 (M152 CP2) | 9 | **9** | 30,002–30,773 | 17 → **26** |
| S6E, DB (M152 CP2) | 7 | **7** | 30,059–30,772 | 5 → **12** |
| S6N, DB (M151) | 5 | **4** (one lost at 30,864) | 30,520–31,135 | 5 → **9** |

So the 30k cap hid about as many Stage 6 clears as it showed. HOLD1's lead on S6E stays (+12 → +14). No episode needed more than 31,135 frames. These are re-reads of known seeds, not new claims; M151's and
M152's verdicts stand at their own cap.

### (b) Mechanism gate — FAIL on hits (36 pairs, stopped at frame 1,500)

| Row (12 pairs) | Life collected, rule on / off | Hits before frame 1,500, on / off | Lives lost, on / off |
|---|---|---|---|
| S6E | 12 / 2 | 10 / 3 | 0 / 0 |
| S6N | 6 / 0 | 10 / 1 | 0 / 0 |
| S6H | 12 / 0 | 17 / 4 | 0 / 0 |
| **All (36)** | **30 = 83 %** (bar ≥ 60 %) / 2 | 37 / 8 = **+0.81 per episode** (bar ≤ +0.25) | 0 / 0 |

- All 36 pairs are equal up to the rule's first changed action.
- The rule does what it says: the fairy dies at a median of frame 710 on S6E, 876 on S6H and 860 on S6N, and every life that drops is collected. On S6N it survives in 6 of 12 episodes with about a quarter
  of its HP left.
- **Why it fails:** the fairy shoots a stream mostly straight down (`stage6/timeline.c`), and the player now stands in it. On S6E and S6H 21 of the 27 hits come while the rule is steering (S6E: 8 of 10 at
  frame 457): the shield's 30-frame check does not prevent them. On S6N 7 of the 10 come later, with the rule silent (around frame 967).
- **What the bar does not see (said here because it matters for the next decision, not to soften the verdict):** every one of the 45 hits was saved by a death-bomb. Nobody lost a life in either arm. So in
  these episodes the trade was about one Bomb for one extra life (which also refills the stock to 3). The gate counts hits, as briefed, so it fails; whether the trade pays over a whole stage was not measured.
- **Consequence, as briefed:** it failed on hits, so AIMB (a remedy for collection only) is not opened, no other variant is tried, and the paired test is not played. `chosen_arm` is null and the driver refuses `m159-cp1`.
- One short AIM episode (48600, 188300) had been played once before the gate as a smoke test, with the same outcome as in the gate.

### (d) Does standing under the boss matter? (report for H160)

Open-loop replays (digest-equal 6/6; 123,685 decisions) of the two lowest M152 CP2 HOLD1 seeds of lineage 48600 on S3L, S5N, S6E. Frames with a damageable boss and no active Bomb:

| | Share of boss frames within 30 px of the boss's x | Damage per frame inside | outside | Ratio |
|---|---|---|---|---|
| S3L | 24 % | 30.4 | 31.8 | 0.96 |
| S5N | 22 % | 33.3 | 28.3 | 1.18 |
| S6E | 14 % | 33.9 | 31.1 | 1.09 |
| **All** | **18 %** | 32.7 | 30.7 | **1.06** (1.07 with the position 12 frames earlier) |

The best band is 30–60 px (39.7 per frame, 1.3 × the rest). **So aiming at bosses would shorten fights by little**: most of the damage does not depend on the position (Reimu A's homing shots). The positions were
chosen by the policy, not at random, and the attacks differ, so this is a description.

### (c) Checks of the standard stack (DB + HOLD1 + LIFE5) at 40k — PASS

- Rule off at cap 30,000 = the committed M152 CP2 HOLD1 episode S6E 48600 / 178486 (made on an Intel runner, replayed on Intel; a clear at 29,179) on all 22 fields, incl. the death-bomb and hold records. LIFE5
  saw no item in it.
- One 40k pipeline per row (48600, seeds 187510–187512): S6E cleared at 29,367, S6N cleared at 29,022, S6H lost at 26,162; stage and difficulty right at every state, clears genuine, replays digest-equal 3/3.
- **Step 0 total: 1,070,979 of 1,500,000 decisions** (gate, identity, pipelines, replays 306,281 + cap check 641,013 + diagnosis 123,685; plus ≈ 2,700 plumbing decisions in no total). Library 47371158…,
  validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18. The gate was played with the driver sha in `checks/gate_driver.json`; the map mode was added afterwards (no episode code changed).

## The Stage 6 map (preregistered; the brief's fallback for a failed gate)

**What is played:** the standard stack alone (DB + HOLD1 + LIFE5, SHORT-143, three lineages, old shield), cap 40,000, on the seeds that were reserved for the paired test: S6E 188000–188015,
S6N 188100–188115, S6H 188200–188215; 144 episodes, 6 shards of 24.

**Claims (separate, no pooling).** First capability on **S6N** and on **S6H**: SUPPORTED iff ≥ **5 of 48** genuine clears at 40k AND every clear genuine AND the row's lowest-seed clear replays digest-equal; else
NOT_SHOWN. The bar is the brief's bar for "the chosen arm"; no arm was chosen, so it is applied to the only arm. This reading is mine and fixed here, before any episode.
**Description only:** S6E; clears by frame 30,000; per-lineage clears; hits, death-bombs and real life losses per episode; LIFE items seen and collected; where AIM would have steered.

**Limits (disclosed in advance).** No comparison arm, so nothing here says which layer helps. The 40k cap was chosen after episodes were seen ending at 30k. Three lineages share 16 seeds per row. M151 already
claimed S6N (5 of 48, DB stack at 30k). If a rule for the fairy is tested later on these seeds, REF is then known in advance. M155 may replace the shield.

**Budget:** ≤ 5.76M worst case; task total then ≤ 7.0M of 10M (hard 12M). Jobs ≤ 330 min. An episode cut by a stop makes the map INCOMPLETE. A crashed episode follows T-20261128-470.

## Result of the map: S6N SUPPORTED (20 of 48), S6H NOT_SHOWN (4 of 48, bar 5)

Runs 49879159765 / 49879187354, 6 shards, 144/144 episodes rc 0 (106–162 min per shard), 3,748,070 decisions + 86,377 for three replays. `map.json`; recompute equal; a separate recount straight from the
episode files agrees. Every clear is genuine; the lowest-seed clear of each row replays digest-equal (3/3). No episode reached the 40,000 cap.

| Row (48 episodes) | Genuine clears (95 % interval) | by frame 30,000 | per lineage 48500 / 48600 / 48700 | Real life losses / episode | Hits / episode | Claim (≥ 5 of 48) |
|---|---|---|---|---|---|---|
| S6E | **29** (46–73 %) | 19 | 6 / 13 / 10 | 2.40 | 5.60 | description only |
| S6N | **20** (29–56 %) | 11 | 5 / 8 / 7 | 2.52 | 5.92 | **SUPPORTED** |
| S6H | **4** (3–20 %) | 3 | 0 / 1 / 3 | 3.04 | 6.73 | **NOT_SHOWN** |

- Clears come at frames 27,885–31,514. At the old 30k cap 20 of the 53 clears would have been cut off.
- No real life was lost with a Bomb in stock. The fairy's extra life fell to the stack by chance in 2 of 144 episodes (both S6E), so LIFE5 played almost no part here.
- S6E and S6N are mostly lost late (median frame 27,799 and 28,186, close to the final boss); S6H is lost earlier (median 20,683).
- **Reading:** Stage 6 Normal is cleared in about two of five games by the standard stack, on new seeds. Stage 6 Hard is at the edge: 4 of 48 is one below the bar, and the interval contains it. No comparison arm, so this
  says nothing about which layer helps. H159 itself (does AIM raise clears?) is M162's question.
