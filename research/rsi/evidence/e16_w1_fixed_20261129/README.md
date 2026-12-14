# M22 / E16 — PPO v2.1 with the W-1 fix (wall mask really on in training)

Brief `claude/taisei-rsi-worker-brief-20261129-i.md`, task M22. Preregistration **T-20261128-107**
(commit 2022c35); result event T-20261128-109. Driver `research/rsi/e16_w1_fixed.py`
(`recompute <this dir>` reproduces `result.json`; `test_e16_w1_fixed.py` does the same in CI).

**Verdict: H22 FALSIFIED** — FIXED / control 8-seed means (42152–42159) 1401.4 / 1982.3 / 1973.0 vs
1585.3 / 2012.9 / 2689.9 (ratio of arm means 0.852 ≤ 1.05; FIXED loses on 3/3 torch seeds).

| torch seed | FIXED 42152–42159 | control (E14 shared) | FIXED 42160–42167 | mask-intervention FIXED / control | jitter FIXED / control | unjustified stay | train mask activity |
|---|---|---|---|---|---|---|---|
| 48800 | 1401.4 | 1585.3 | 1376.0 | 0.383 / 0.512 | 0.307 / 0.245 | 0.184 | 0.303 |
| 48900 | 1982.3 | 2012.9 | 1921.8 | 0.348 / 0.458 | 0.286 / 0.338 | 0.134 | 0.345 |
| 49000 | 1973.0 | 2689.9 | 2245.6 | 0.482 / 0.334 | 0.369 / 0.497 | 0.138 | 0.348 |

- Mask-intervention mean 0.404 vs control 0.435 (SUPPORTED needed ≤ 0.217).
- FREEZE gate v2 FAIL 3/3 (jitter rule fails 3/3; unjustified stay 0.13–0.18) → by the brief's fallback,
  **"dithering is not a wall artefact"**.
- Bombs 0, fatal outward-wall commands 0, 0 clears; every episode is a 3-death game over.
- Training-time mask activity (share of training decisions where the current-state mask removed ≥ 1
  action): 0.30 / 0.35 / 0.35 (legacy flag: 0 / 20,480 in the determinism check), so the fix is
  really active in training.

Layout: `checks/` (pre-preregistration: determinism check log + compact control re-evaluation
traces with pre-mask argmax, `checks.json`), `fixed_<seed>/` (model.pt — not promoted, train.jsonl
with `train_mask_activity`, eval traces/reports for 42152–42167, benign native stderr logs),
`jobs.json`, `provenance.json`, `result.json`, `SHA256SUMS`.

Library sha256 da61bb6c… (this session's build; validate_rebuilt_sim 6/6 PASS), torch 2.9.1 CPU,
2 cores, 1 torch thread per process. Decisions: run 3,096,800 (training 3 × 1,000,000 + evaluations)
+ checks 75,584 before the preregistration. Longest job 1,451 s.
