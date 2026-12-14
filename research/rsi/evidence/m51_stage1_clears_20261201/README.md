# M51 — can a learned student clear Stage 1? (brief 2026-12-01)

Preregistration **T-20261128-165** (commit b51b11a), result event in the same commit as this README.
Driver: `research/rsi/m51_stage1_clears.py` (unchanged since the preregistration). Measurement on committed
checkpoints; no training; nothing promoted.

## Verdict (preregistered rule, per family, primary = wall mask on)

| Family | clears /16 per candidate (48500 / 48600 / 48700) | Bombs | fatal outward-wall | **H51** |
|---|---|---|---|---|
| E23 (anchored PPO + TSKILL3, M41) | 11 / 8 / 10 | 0 | 0 | **SUPPORTED** |
| E22c (DAgger + TSKILL3, M44) | 13 / 15 / 14 | 0 | 0 | **SUPPORTED** |

SUPPORTED = at least 2/3 candidates clear at least 8/16, with Bombs 0 and fatal outward-wall 0 over the family's
48 episodes. All 96 primary episodes completed (0 failed, 0 skipped).

**These are the first Stage 1 clears by learned agents:** 71/96 primary episodes end in a stage clear.

## Primary evaluation (Stage 1 Easy, 16 dev seeds 42152–42167, 20k cap, mask on, deterministic, skills NONE)

| Candidate | mean alive | clears | deaths | mask-intervention | boss damage (mean) | distinct first hit | seeds with no hit |
|---|---|---|---|---|---|---|---|
| e23_48500 | 12,176.9 | 11 | 31 | 0.0028 | 134,241 | 15 | 2 |
| e23_48600 | 12,098.5 | 8 | 35 | 0.0061 | 118,723 | 15 | 1 |
| e23_48700 | 11,781.9 | 10 | 30 | 0.0129 | 134,543 | 15 | 2 |
| e22c_48500 | 12,598.2 | 13 | 20 | 0.0018 | 148,045 | 12 | 5 |
| e22c_48600 | 12,463.9 | 15 | 15 | 0.0127 | 149,444 | 10 | 7 |
| e22c_48700 | 12,390.7 | 14 | 21 | 0.0009 | 150,074 | 12 | 5 |

There were no truncations: every episode either cleared or ended in a 3-death game over, so the 20k cap never
bound.

**Teacher gap (report only):**
- The v3-m3 teacher (M37, 20k cap) has mean 12,446.0 with 15/16 clears.
- E23 family mean 12,019.1 = **0.966** × teacher; 29/48 clears (9.7 per 16).
- E22c family mean 12,484.3 = **1.003** × teacher; 42/48 clears (14.0 per 16).

**Where the deaths are** (hits by segment, from the pre-step boss state). Segment names:
- `midboss` = the first boss.active run (logical frames 2700–~4460);
- `boss_a<k>` = the stage boss (from frame 7440), attack phase k;
- `post_midboss` = the gap between them;
- `opening` = before the midboss.

| Candidate | opening | midboss | post_midboss | boss a0 | a1 | a2 | a3 |
|---|---|---|---|---|---|---|---|
| e23_48500 | 0 | 0 | 2 | 11 | 2 | 13 | 3 |
| e23_48600 | 1 | 7 | 5 | 6 | 5 | 6 | 5 |
| e23_48700 | 0 | 1 | 5 | 5 | 5 | 7 | 7 |
| e22c_48500 | 0 | 0 | 4 | 3 | 1 | 7 | 5 |
| e22c_48600 | 0 | 0 | 1 | 2 | 4 | 6 | 2 |
| e22c_48700 | 3 | 1 | 6 | 6 | 0 | 2 | 3 |

116 of 152 hits (76%) are in the stage-boss fight. The two most frequent phases are a2 (41) and a0 (33).

**Report-only metrics:**
- Seeds beyond the v3-m3 teacher's alive frames: 7 / 9 / 3 (E23), 12 / 10 / 5 (E22c). A faster boss kill lowers the
  alive frames of a clear, so this count is not a quality ranking between clears.
- Clears where the teacher failed: 0–1 per candidate.
- Gate v2 with the v3-m3 shadow fails on all 6 candidates, always on unjustified stay (0.032–0.062 vs 0.02). Jitter
  passes. Per M33 this flag has no oracle precision.

## Report only: E22c unmasked at the 20k cap (E22c's own eval child)

| Candidate | mean alive | clears | deaths | fatal outward-wall | committed 10k unmasked mean |
|---|---|---|---|---|---|
| e22c_48500 | 12,634.2 | **16** | 11 | 1 | 9,973.4 |
| e22c_48600 | 12,281.5 | 14 | 14 | 1 | 9,968.9 |
| e22c_48700 | 11,818.7 | 12 | 25 | 3 | 9,824.9 |

## Validity

- **Pipeline check before the preregistration** (`checks/`, `SHA256SUMS.prereg`): with the cap configured at 20,000,
  E23-48500 (primary path) and E22c-48500 (unmasked path) on seed 42152 reproduce their committed 10k-cap traces
  row for row for all 10,000 decisions (0 mismatches). Each check episode stopped after its 10,000th row, for
  20,000 decisions in total.
- Model sha256 was checked against the source SHA256SUMS before every episode. The observer's moves equal the trace
  moves in every episode.
- 144 jobs, rc 0, longest ~96 s.
- `python research/rsi/m51_stage1_clears.py recompute research/rsi/evidence/m51_stage1_clears_20261201` gives
  `result_reproduced: true`.
- `.tsr` is kept for every won primary episode (71 files, `maskon/<cand>/eval_<seed>.tsr`). **M53's episode by the
  brief's rule** is the E23 candidate with the most clears, e23_48500 (11), on its lowest cleared seed, **42154**
  (`maskon/e23_48500/eval_42154.tsr`).

## Decisions

| Item | Decisions |
|---|---|
| Checks | 20,000 |
| Primary | 1,186,630 |
| Report-only unmasked | 591,223 |
| **Total** | **1,797,853** (hard stop 3.0M) |

- Library sha256 9a7d5999fe61… (`build_rebuilt_sim.sh`, headless SDL3).
- torch 2.9.1 CPU.
- The unmasked per-step shadow files (E22c child) stayed outside the repo, in the work dir.

## Limits

- One checkpoint per parent.
- The dev seeds share long identical prefixes, so the effective sample per candidate is below 16 (distinct
  first-hit decisions 10–15).
- Segment naming assumes Stage 1's midboss-then-boss structure. The per-episode boss runs are in `result.json`
  (`boss_runs`) so this can be checked.
- E22c's primary path (mask on, E17 eval child) differs from its committed unmasked contract, so the unmasked 20k
  table is report-only.
- The beyond-teacher counts compare alive frames (see above).
