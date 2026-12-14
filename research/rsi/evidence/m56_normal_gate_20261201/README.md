# M56 — Normal-difficulty gate, teacher-first (measurement, no training)

Brief: claude/taisei-rsi-worker-brief-20261201-b.md task M56, carried unchanged by brief 2026-12-01-c (rank 1, lane A).
Driver: `research/rsi/m56_normal_gate.py` (tests `research/rsi/test_m56_normal_gate.py`).
Preregistration: ledger **T-20261128-177** (kind experiment_plan), committed before the motion audit and the evaluation.

## Design (preregistered)
- Stage 1, **difficulty 2 (Normal)**, passed explicitly as `--difficulty 2` on every child command line and recorded per
  episode in `<prefix>.difficulty.json` (configured value + the simulator's own `State.difficulty`, read from the pre-step
  snapshot at every decision; any mismatch fails closed). Reimu A, skills NONE, deterministic, 16 dev seeds 42152–42167,
  20k cap.
- Policies: v3-m3 teacher (M37 planner path, unmasked); E23 ×3 and E22c ×3 (M51 primary path, wall mask on). The only
  change to M51's path is the cap wrapper, which maps the committed EnvConfig (10k, Easy; anything else fails closed) to
  (20k, D).
- Motion audit first: M48 method unchanged, v3-m3-driven, Stage 1 Normal, training seeds 47970–47973, 10k cap each.
  MATERIAL ≥ 1% / NEGLIGIBLE < 0.1% of vulnerable decisions with an exported-velocity-inconsistent bullet within 48 px.
  MATERIAL → evaluation still runs, the teacher is labelled "v3-m3 without the motion fix", and teacher v3.1 (M49) runs as a
  report-only arm (last, budget-gated).
- Criteria (brief verbatim): H56a SUPPORTED iff teacher clears ≥ 8/16 and Bombs 0; FALSIFIED iff ≤ 2/16; else
  INDETERMINATE. H56b SUPPORTED iff the best family's mean clears per candidate ≥ 0.5 × teacher clears (teacher ≥ 4);
  FALSIFIED iff ≤ 0.2 ×; else INDETERMINATE; teacher clears < 4 → UNTESTED. Incomplete → INDETERMINATE.
- Budget: hard stop 2.5M decisions (checks + audit + evaluation).

## Pipeline checks (checks/, before the preregistration) — PASS, 26,671 decisions
| check | what | result |
|---|---|---|
| c1 | difficulty 1, e22c_48500, 42152, 20k (M51 primary path) | trace 12,896/12,896 rows, observer rows and report **identical** to M51's committed episode; State.difficulty = 1 |
| c2 | difficulty 1, v3-m3, 42160, 20k (M37 path) | trace 12,575/12,575 rows and report **identical** to M37's committed eval/s1_m3/42160; State.difficulty = 1 |
| c3 | difficulty 2, v3-m3, 42160, cap 600 | State.difficulty = 2 at every decision; enemy bullets differ from Easy from decision 204 (sum over 600 decisions 3,427 vs 1,771) |
| c4 | difficulty 2, e22c_48500, 42152, stopped after 600 rows | State.difficulty = 2; enemy bullets differ from decision 204 (4,515 vs 1,769) |

Native stderr files are Taisei's normal start-up warnings (no fullscreen modes, no LANG, no progress file).

## Result (appended after the run; the design above is unchanged)
Run 10:31–11:10 SGT, 2 parallel processes, 0 failed / 0 skipped jobs. Library sha256 8b201236…, torch 2.9.1+cu128 CPU.
`m56_normal_gate.py recompute` → result reproduced.

**Motion audit (audit/, before the evaluation): NEGLIGIBLE** — 0 / 36,554 vulnerable decisions on Stage 1 Normal
(seeds 47970–47973, 10k cap) have an exported-velocity-inconsistent bullet within 48 px. State.difficulty = 2 on every
audit decision. So the teacher is plain "v3-m3" and no v3.1 arm was run.

**H56a FALSIFIED** — the v3-m3 teacher clears Stage 1 Normal on **2/16** dev seeds (42158, 42163; ≤ 2 → FALSIFIED),
Bombs 0. **H56b UNTESTED** (teacher clears 2 < 4).

| policy (Stage 1 Normal, 20k cap) | clears | deaths | mean alive | clear-as-cap | boss dmg | score | distinct first hit | Easy clears / deaths (M37 / M51) |
|---|---|---|---|---|---|---|---|---|
| v3-m3 teacher | 2 | 46 | 8,611 | 9,522 | 63,555 | 194,662 | **5** | 15 / 8 |
| E23-48500 | **4** | 41 | 8,805 | 10,736 | 70,809 | 344,239 | 16 | 11 / 31 |
| E23-48600 | 0 | 48 | 5,708 | 5,708 | 24,067 | 89,095 | 15 | 8 / 35 |
| E23-48700 | 0 | 48 | 6,866 | 6,866 | 29,804 | 119,021 | 16 | 10 / 30 |
| E22c-48500 | 1 | 47 | 6,761 | 7,237 | 41,005 | 172,409 | 14 | 13 / 20 |
| E22c-48600 | 1 | 47 | 6,138 | 6,536 | 38,853 | 130,019 | 16 | 15 / 15 |
| E22c-48700 | 1 | 46 | 6,582 | 7,044 | 35,249 | 156,331 | 15 | 14 / 21 |

Family clears: E23 4 / 0 / 0 (mean 1.33), E22c 1 / 1 / 1 (mean 1.00). Bombs 0 and fatal outward-wall 0 everywhere
(students mask on; the unmasked teacher also 0).

Report-only observations:
- **The teacher dies at one seed-independent moment**: its first hit is at decision 3,246–3,253 in the midboss's attack
  phase 1 (`midboss_a1`) on 15/16 seeds (the 16th, 42156, at 1,880 in the opening) → only 5 distinct first-hit decisions.
  Teacher hits: post_midboss 18, midboss_a1 17, boss_a1 9, boss_a3 1, opening 1. This is the Stage 3 decision-635 pattern
  (M45) again: a deterministic, seed-independent failure of the planner, now on Stage 1 Normal, with no motion-export
  defect behind it (audit NEGLIGIBLE).
- The students fail earlier and more diversely (14–16 distinct first-hit decisions; most hits midboss / post_midboss), but
  E23-48500 clears 4/16 (> teacher 2/16) and has the best clear-as-cap (10,736 vs teacher 9,522).
- Normal vs Easy: enemy bullets per decision (observer) 69–93 on Normal; `projectile_count` (all projectiles incl. player
  shots, same field as the committed Easy traces) 87–111 per decision on Normal vs 69–75 on Easy. In the first 600
  decisions of the check episodes Normal has 1.9–2.6× Easy's enemy bullets.
- P2 baseline: score per episode on Normal 89k–344k (Easy 384k–670k). `point_item_value` is ~10.6–11.1k on both
  difficulties (it is the per-item value reached, not a pickup count; no pickup count is exported in the report).
- Decisions: checks 26,671 + audit 38,436 + evaluation 813,110 = **878,217** (hard stop 2.5M).

Next step by the brief's fixed rule (H56a FALSIFIED): **diagnose the teacher on Normal first (M45-style); no student
training on Normal.** The candidate locus is the midboss attack phase 1 near decision ~3,250.
