# M93 — COMBO shield horizon / fallback sweep (lane A)

**Task:** brief `claude/taisei-rsi-worker-brief-20261210-d.md` rank 2 (supervisor Cycle 57), lane A after SEALED-2 +
VID-2 in the same session. **Driver:** `research/rsi/m93_shield_sweep.py`; new pure shield wrapper
`research/rsi/tti_shield_ext.py` (`tti_shield.py` 1ceaa6d4… unchanged and reused); tests
`research/rsi/test_m93_shield_sweep.py`. Decision-time only, no training.

## Preregistration (written before any M93 val / dev episode; criteria verbatim from the brief)

**H93:** the M81 shield at h = 30 is not the best decision-time setting for COMBO on Stage 3 Easy and Stage 1 Hard; a
longer horizon and/or a least-bad fallback raises COMBO survival there without hurting Normal/Easy.

**Arms** (policy = M75 index-107 per lineage 48500 / 48600 / 48700, `m75_arm_of_<p>/cp3_model_phase107.pt`,
sha-gated against M75's SHA256SUMS, as M85 / M89 COMBO; everything else unchanged — TSKILL3 v1, `torch_ppo.evaluate`
deterministic argmax, wall mask on, skills NONE, 20k cap, every episode under M56's difficulty observer, fail closed):
- **S30** (reference = M81 rule, h = 30): `m81_tti_shield.ShieldGuard(h = 30)` unchanged (= the M85 / M89 COMBO agent);
- **S45** (h = 45), **S59** (h = 59; max decodable, t = 60 encodes as 0): `tti_shield_ext.shield_action_ext(h, fallback=False)`;
- **S30F** (h = 30 + fallback): when no valid action is free of a predicted hit within h, play the valid action with
  the latest predicted first hit, ties by logit order then index, instead of a*.

**Seeds (lane A, scanned free before this preregistration; 133500 is M91's):** Stage 3 Easy val 133000–133007 and
Stage 1 Hard val 133100–133107, each played by all 3 lineages (24 episodes per arm per stage); Normal guard
133200–133203 (12 per arm). Pipeline check seed 133250 (Hard). Dev 42152–42167 only in CP2.

**Episode values:** 20k value = 20,000 if cleared, else alive frames (clear = 20,000, QA-15). Any 10k-truncated
report uses `m87.value10` (frames ≥ 10,000 → 10,000, else alive frames; audit 17).

| CP | Content | Pass (all) |
|---|---|---|
| 1 | val, all 4 arms: S3 Easy 20k, Hard 20k, Normal guard 20k | Select **one** arm among S45/S59/S30F by score = pooled S3 20k mean + pooled Hard 20k mean (clear = 20,000); ties → the earlier of S45, S59, S30F. PASS iff selected score ≥ **1.04 ×** S30's AND its S3 ≥ 1.00 × S30's AND its Hard ≥ 1.00 × S30's AND Normal clears ≥ S30's − 1 AND override rate ≤ 15 % of alive decisions (all its CP1 episodes) AND Bombs 0 (all CP1 episodes) |
| 2 | dev 42152–42167, selected arm only (3 lineages): S3 Easy 20k, Hard 20k, Normal 20k, Easy 20k | **SUPPORTED** iff S3 dev 20k mean ≥ **1.05 × 13,247.15 = 13,909.51** (M85 COMBO dev) AND Hard dev 20k mean ≥ **13,053.6** (M89 COMBO dev) AND Normal ≥ 47/48 AND Easy ≥ 46/48 with ≤ 12 deaths AND Bombs 0. **FALSIFIED:** CP1 FAIL or S3 dev < 1.00 × 13,247.15. Else INDETERMINATE |

**Self-continue to CP2 only on an unambiguous CP1 pass** (brief: > 2 % relative per condition, or ≥ 1 count):
score ≥ 1.04 × 1.02 × S30's, S3 and Hard ≥ 1.02 × S30's, Normal clears ≥ S30's, override rate × 1.02 ≤ 15 %, Bombs 0.
Otherwise stop and wake the supervisor.

**Report:** S3 and Hard dev clears (vs 12/48 and 12/48), deaths by class (`m7.classify_fatal`; laser-proximate share),
override and action-change rates, stay share (freeze check), fallback activations (S30F), 10k-truncated S3 (value10).

**Fallback (brief):** CP1 FAIL → h = 30 stays; shield gains must come from better hit prediction (not the horizon);
stop, wake the supervisor.

**Execution:** CP1 and CP2 on GitHub-hosted runners, one job per lineage with all arms in the same job (same CPU,
recorded; per-vendor F0′), pinned math env, collected with manifests (`collect`). **Budget:** ≤ 5.5M decisions
expected (checks ≤ 0.1M, CP1 ≈ 2.9M, CP2 ≈ 2.4M), hard stop 6.5M (checks 0.1M + CP1 3.4M = 3 × 1,133,333 per job +
CP2 3.0M = 3 × 1,000,000 per job); ≤ 2 worker runs; by 2026-12-13 18:00 SGT. CP1 episodes are scheduled S3 / Hard
interleaved per seed with all 4 arms side by side, Normal guard last.

## Pre-registration checks (done before the preregistration; no val / dev seed) — `checks/checks.json`: **all PASS**, 44,129 decisions

| Check | Result |
|---|---|
| Seed scan | 133000–133007, 133100–133107, 133200–133203, 133250: free (no evidence overlap, no ledger seed hit, inside lane A, outside used/forbidden blocks; 133500 = M91) |
| Fixture (M81 committed shield rows) | 312/312 rows: S30 identical to M81 and to the committed rows; S45 / S59 / S30F `tti_shield_ext` at h = 30 without fallback reproduces `tti_shield` |
| Identity (re-simulated M85 CP1 COMBO episode m75_arm_of_48600, Stage 3 Easy, 108000) | report (digest 15855146161172248544), trace and shield rows **identical** to M85's committed Intel-runner episode, 10,554 decisions |
| Pipeline, 133250 Hard (lineage 48500) | S45: rc 0, 8,377 decisions, 357 overrides; S59: rc 0, 12,277 decisions, 1,164 overrides; S30F: rc 0, 12,921 decisions, 375 overrides, 8 fallbacks; guard rows consistent; difficulty [3] throughout; Bombs 0 |
| Models | 48500 / 48600 / 48700 index-107 sha256 = M75 SHA256SUMS |

Pins (`pins.json`, checked in every child): tti_shield 1ceaa6d4…, m81_tti_shield ac5913c9…, m56_normal_gate
7cfff759…, tti_shield_ext 4690b012…, m85_combo_shield 656c17a5…. Library `2947225e…b223`, torch 2.9.1 CPU,
Intel Xeon @ 2.30 GHz (checks); runners record their own CPU.

## CP1 result — **PASS (unambiguous)**, selected arm **S30F** (h = 30 + fallback)

Fan-out run **48471574444** (spec `m93-cp1-20261210` @ c213e0c9; one job per lineage, all 4 arms in the job, pinned
math env): 48500 Intel Xeon 6975P-C 38.6 min, 48600 AMD EPYC 9V45 37.0 min, 48700 Intel Xeon 6975P-C 38.2 min; all
rc 0, 0 episodes cut; collected with `collect --cp cp1 --job-id m93-cp1-20261210` (per-job SHA256SUMS checked) →
`cp1/cp1.json`, episodes under `cp1/{s3e,s1h,s1n}/<lineage>/<arm>/`. **2,923,325 decisions** (≤ 3.4M CP1 hard stop).

| Arm | S3 Easy val 20k mean (24) | Hard val 20k mean (24) | Score | × S30 | S3 clears / deaths | Hard clears / deaths | Normal clears (12) / deaths | Override % alive | Bombs |
|---|---|---|---|---|---|---|---|---|---|
| S30 (ref) | 12,424.25 | 13,153.75 | 25,578.00 | 1.000 | 4 / 67 | 5 / 64 | 12 / 0 | 2.52 | 0 |
| S45 | 12,493.67 | 13,484.79 | 25,978.46 | 1.016 | 5 / 67 | 6 / 61 | 12 / 1 | 4.35 | 0 |
| S59 | 12,414.96 | 15,026.71 | 27,441.67 | 1.073 | 5 / 66 | 10 / 53 | 12 / 2 | 7.06 | 0 |
| **S30F** | **13,495.88** | **15,485.33** | **28,981.21** | **1.133** | 6 / 65 | **12** / 50 | 12 / 0 | 2.47 | 0 |

Selection (score, ties S45 → S59 → S30F): **S30F**. Conditions: score 1.133 ≥ 1.04 ✔; S3 1.086 × S30 ≥ 1.00 ✔; Hard
1.177 × S30 ≥ 1.00 ✔; Normal clears 12 ≥ 12 − 1 ✔; override 2.47 % ≤ 15 % ✔; Bombs 0 in all 240 CP1 episodes ✔ →
**PASS**. Unambiguous (preregistered margins): score 1.133 ≥ 1.0608, S3 1.086 and Hard 1.177 ≥ 1.02, Normal 12 ≥ 12,
override 2.47 % × 1.02 = 2.52 % ≤ 15 %, Bombs 0 → **self-continue to CP2**.

Report only: S30F fallback activations 851 (0.11 % of its alive decisions); per lineage S30F vs S30 S3 11,743.0 /
16,240.8 / 12,503.9 vs 12,278.1 / 12,334.6 / 12,660.0 (48500 and 48700 lower, 48600 much higher) and Hard 15,818.9 /
14,674.5 / 15,962.6 vs 14,800.5 / 11,420.1 / 13,240.6 (3/3 higher); 10k-truncated S3 9,294.6 vs 9,378.4 and Hard
9,833.5 vs 9,986.2 (the gain is in the second half of the episodes); fatal transitions 115 vs 131, laser-proximate
share 0.252 vs 0.267; action-change rate 0.184 vs 0.186; stay share 0.700 vs 0.697 (no freeze). S59 raised Hard
(10 clears) but overrode 7.1 % of alive decisions and added Normal deaths; S45 ≈ S30.

## CP2 result (dev 42152–42167, S30F only) — **H93 INDETERMINATE** (final)

Fan-out run **48478631805** (spec `m93-cp2-20261210` @ e015ae61; one job per lineage): 48500 AMD EPYC 7763 41.0 min,
48600 AMD EPYC 7763 38.3 min, 48700 Intel Xeon 6975P-C 26.0 min; all rc 0, 0 episodes cut; collected with
`collect --cp cp2 --job-id m93-cp2-20261210` (manifests checked) → `cp2/cp2.json`. **2,387,415 decisions** (≤ 3.0M).

| Condition (preregistered) | Result | Threshold | |
|---|---|---|---|
| Stage 3 Easy dev 20k mean (48) | **13,680.44** (= 1.0327 × M85 COMBO 13,247.15) | ≥ 13,909.51 (1.05×) | ✘ |
| Stage 1 Hard dev 20k mean (48) | **15,956.33** (= 1.2224 × M89 COMBO 13,053.6) | ≥ 13,053.6 | ✔ |
| Stage 1 Normal clears | **48/48** (7 deaths) | ≥ 47/48 | ✔ |
| Stage 1 Easy clears / deaths | **48/48**, 2 deaths | ≥ 46/48, ≤ 12 | ✔ |
| Bombs | 0 | 0 | ✔ |

S3 misses the SUPPORTED bar (−1.65 % short) but is not below 1.00 × 13,247.15 → not FALSIFIED → **INDETERMINATE**
(preregistered: "Otherwise INDETERMINATE").

Report only: **Stage 1 Hard dev clears 26/48** (M89 COMBO 12/48; per lineage 20k mean 16,212.0 / 14,462.2 / 17,194.8);
Stage 3 Easy dev clears **11/48** (M85 COMBO 12/48; per lineage 15,381.3 / 12,572.2 / 13,087.8); 10k-truncated S3
9,799.19 (M85 COMBO 9,678.71) and Hard 9,957.65; fatal transitions 236 (S3 131, Hard 96, Normal 7, Easy 2),
laser-proximate share 0.186; override 1.86 % of alive decisions; fallback activations 2,009; action-change rate 0.172;
stay share 0.715. Vendors differ from the M85 / M89 references (per-vendor F0′; each comparison is across runs, as
preregistered).

**M93 total decisions 5,354,869** (checks 44,129 + CP1 2,923,325 + CP2 2,387,415) ≤ 5.5M expected, 6.5M hard stop;
1 worker run of ≤ 2.
