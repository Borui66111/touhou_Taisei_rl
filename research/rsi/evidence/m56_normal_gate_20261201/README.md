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
