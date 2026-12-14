# M96 — COMBO base policy: M87 ARM-71 (C71) vs M75-107 (C107), both + S30F (lane B, no training)

Brief `claude/taisei-rsi-worker-brief-20261210-e.md`, task M96 (rank 4, lane B; supervisor Cycle 60), taken in the same
lane-B session after M92 stopped at CP1 (brief -e session plan). Driver `research/rsi/m96_combo_base.py`, tests
`research/rsi/test_m96_combo_base.py`.

## Preregistration (written before any M96 val or dev episode)

**H96 (brief, verbatim):** the shield-distilled policy M87 ARM-71 is a better base for the S30F shield than M75 index-107
(learned-only Normal 45/48 vs 41/48; S3 20k 1.19 × CONTROL), raising COMBO Stage 3 Easy and Stage 1 Hard.

**Design.**
- **Driver:** thin wrapper over `m93_shield_sweep.py` (sha256 `3e2b8383…` pinned). M93's episode child runs unchanged
  (torch_ppo.evaluate deterministic argmax, wall mask on, skills NONE, TSKILL3 v1, M56 difficulty observer fail-closed at
  reset and every pre-step state, 20k cap; S30F = `tti_shield_ext.shield_action_ext(h = 30, fallback = True)`); its pins
  stay in force (`tti_shield.py` 1ceaa6d4…, `m81_tti_shield.py` ac5913c9…, `m56_normal_gate.py` 7cfff759…, and M93's
  `pins.json`: `tti_shield_ext.py` 4690b012…, `m85_combo_shield.py` 656c17a5…). Only M93's module constants are rebound
  (task id, out dir, candidate models, arm list = S30F only, seed gate, child path). No shield-code change.
- **Arms (both + S30F):** **C107** = `m75_arm_of_<p>` = M75 `cp3_model_phase107.pt` (sha256 gate: M75 SHA256SUMS, as
  M85 / M93); **C71** = `m87_shield_of_<p>` = M87 ARM index-71 `cp1_model_phase71.pt` in
  `fanout/results/m87-cp1b-20261210/cp1-<p>/` (gate: file = committed `cp1_state_phase71.json` = runner manifest).
  M92 CP2 was not SUPPORTED before M96 started → **no C89 arm** (as briefed).
- **Execution:** GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded): spec `m96-cp1-20261210`, one job
  per lineage with both arms (same CPU); outputs committed back and collected with manifests (`m96_combo_base.py
  collect`).

**Seeds (lane B; scanned before this preregistration, `checks/checks.json` → `seed_scan`):** CP1 val Stage 1 Hard
**123000–123007**, Stage 3 Easy **123100–123107** (each × 3 lineages = 24 episodes per arm per stage), Stage 1 Normal
guard **123200–123203** (12 per arm); check seed 123250 (pipeline only, not in any criterion). 0 overlaps of these seeds
in 18,682 evidence + fan-out result files (44,962 seed integers), 0 ledger seed-key / text hits, no used range. The
block-wide scan of 123000–123299 also saw 18 values 123299 — all M92's `m92_cfg` record of lineage 48600's torch-side request
bound (122300 + 999, never a played seed); classified, not an M96 seed. Dev 42152–42167 only in CP2. Never
104000–109999 / 130000–139999 (lane A); sealed never.

### Checkpoints and criteria (brief verbatim; readings fixed here before any data)

| CP | Content | Pass (all) | Expected decisions / wall |
|---|---|---|---|
| 1 (val) | C71 vs C107, both + S30F: Hard 20k, S3 Easy 20k, Normal guard 20k | candidate (C71) score (S3 + Hard 20k means) ≥ **1.04 ×** C107's AND each stage ≥ 1.00 × C107's AND Normal clears ≥ C107's − 1 AND Bombs 0 → CP2 (unambiguous margins as usual) | 120 episodes ≈ 1.46M (M93 CP1 ≈ 12.2k per episode); ≈ 45–60 min per runner job |
| 2 (dev, C71 only, 3 lineages: S3 Easy, Hard, Normal, Easy 20k) | | **SUPPORTED** iff S3 dev 20k mean ≥ **1.03 × 13,680.44 = 14,090.85** AND Hard dev 20k mean ≥ **1.03 × 15,956.33 = 16,435.02** AND Normal ≥ 47/48 AND Easy ≥ 46/48 with ≤ 12 deaths AND Bombs 0. **FALSIFIED:** CP1 FAIL or both stages < 1.00 × the M93 S30F dev values. Else INDETERMINATE | 192 episodes ≈ 2.39M (M93 CP2 2,387,415) |

Readings:
- **value20** = 20,000 if cleared, else alive frames (QA-15; `m93.value20`). **Stage mean** = pooled mean of value20 over
  the arm's episodes of that stage (24 in CP1, 48 in CP2; = mean of the 3 lineage means since counts are equal).
  **Score** = S3 Easy mean + Stage 1 Hard mean.
- **Normal clears** pooled over 12 CP1 episodes per arm. **Bombs 0** over all CP1 episodes of both arms (as M93).
- **Unambiguous CP1 pass** (self-continue to CP2): > 2 % relative margin on each ratio condition (score > 1.04 × 1.02 ×
  C107's; S3 and Hard > 1.02 × C107's), Normal clears ≥ C107's (≥ 1 count over), Bombs 0. Otherwise stop and wake the
  supervisor.
- **CP2 references (exact, M93 CP2 S30F on M75-107, `evidence/m93_shield_sweep_20261210/cp2/cp2.json`):** S3
  218,887 / 16 = 13,680.4375 → 1.03 × = 14,090.850625; Hard 47,869 / 3 = 15,956.333 → 1.03 × = 16,435.0233.
- 10k-truncated reports (if any) use `m87.value10` (frames ≥ 10,000 → 10,000, else alive frames).

**Report (no criterion):** Stage 3 and Hard clears per arm (CP2 vs M93's 11/48 and 26/48); per-lineage means; deaths by
class (laser-proximate share), override / action-change rates, stay share (freeze check), fallback activations.

**Budget.** M96 ≤ **4.0M** decisions (expected ≈ 3.9M: checks 38,348 + CP1 ≈ 1.46M + CP2 ≈ 2.39M), **hard stop 5.0M**.
CP1 per-job hard stop **820,000** (40 episodes × 20,015 = 800,600) → CP1 line 2.46M worst; CP2 per-job hard stop =
min(64 × 20,015, ⌊(5.0M − decisions used through CP1) / 3⌋). 1 worker run (runners may outlive the session: collect in
the next lane-B dispatch); by 2026-12-13 18:00 SGT.

**Fallback (brief):** CP1 FAIL → distillation helps the policy alone but not under the shield; stop, wake the supervisor.

### Checks (before this preregistration; `checks/checks.json`, all PASS; 38,348 decisions)
- Pins: `m93_shield_sweep.py` 3e2b8383…; M93's fixed pins + `pins.json` unchanged; M93's fixture check (S30 = M81 on
  M85's committed fixture rows) PASS.
- Model gates: all 6 candidates' file sha256 = committed (C107: M75 SHA256SUMS; C71: state = manifest).
- **Identity:** the C107 S30F path through this binding reproduces M93's committed CP1 episode
  `cp1/s1h/m75_arm_of_48500/s30f/133100` (Intel Xeon 6975P-C runner) exactly — report (digest 4514421058684727178), trace
  and shield rows identical; 12,660 decisions (local Intel Xeon @ 2.10GHz, pinned math env).
- **C71 pipeline (check seed 123250, lineage 48500):** Stage 1 Hard — difficulty [3] every step, 11,815 decisions,
  3 deaths, 298 overrides, 7 fallbacks, guard rows consistent, Bombs 0; Stage 3 Easy — difficulty [1], 13,873 decisions,
  3 deaths, 287 overrides, 59 fallbacks, consistent, Bombs 0; model sha256 = M87 ARM-71 48500 (4b7aa00d…).

## CP1 result — FAIL → H96 FALSIFIED (preregistered: "FALSIFIED: CP1 FAIL"); no CP2 / dev episode

Fan-out run **48495519300** (spec `m96-cp1-20261210`, pinned math env; one job per lineage, both arms per job):
48500 Intel Xeon 6975P-C 21 min, 48600 AMD EPYC 7763 30 min, 48700 AMD EPYC 9V45 20 min; rc 0; 120 / 120 episodes;
outputs committed back to `research/rsi/fanout/results/m96-cp1-20261210/cp1-<p>/` and collected with manifests
(`m96_combo_base.py collect --cp cp1`) into `cp1/` (`cp1/cp1.json`). Every episode: difficulty as its block at every
step, guard rows consistent, task id M96.

| (24 episodes per stage, 12 Normal) | C107 (M75-107) + S30F | C71 (M87 ARM-71) + S30F | ratio C71 / C107 |
|---|---|---|---|
| Stage 3 Easy 20k mean (clears, deaths) | 15,263.54 (10/24, 57) | 15,291.58 (11/24, 56) | 1.0018 |
| Stage 1 Hard 20k mean (clears, deaths) | 14,500.42 (10/24, 53) | 14,107.54 (9/24, 58) | **0.9729** |
| score (S3 + Hard) | 29,763.96 | 29,399.13 | **0.9877** |
| Stage 1 Normal clears (deaths) | 12/12 (2) | 12/12 (1) | |

- Score ≥ 1.04 × C107: 29,399.13 vs 30,954.52 → **FAIL**; S3 ≥ 1.00 × → pass (1.0018); Hard ≥ 1.00 × → **FAIL** (0.973);
  Normal 12 ≥ 11 → pass; Bombs 0 (all 120 episodes) → pass. **CP1 FAIL → H96 FALSIFIED** (brief fallback: distillation
  helps the policy alone but not under the shield).
- Per lineage (S3 / Hard 20k means), C107 vs C71: 48500 16,670 / 17,707 vs 15,451 / 15,132; 48600 14,750 / 11,721 vs
  15,943 / 11,706; 48700 14,371 / 14,073 vs 14,481 / 15,485 — C71 wins 48600 S3 and 48700 Hard, loses 48500 on both.
- Mechanism (report only): S30F override rate (alive decisions) C71 2.26 % (S3) / 2.40 % (Hard) vs C107 2.95 % / 2.78 %
  (the distilled policy needs fewer overrides) but fallback activations on S3 917 vs 572; stay share C71 0.733 / 0.706
  vs C107 0.694 / 0.686; fatal classes S3 C71 bullet-only 37 / both 8 / laser 4 / neither 7 (C107 32 / 13 / 6 / 6);
  Hard C71 laser-proximate 28 of 58 deaths vs C107 19 of 53.

**Decisions:** checks 38,348 + CP1 1,526,417 = **M96 1,564,765** of 4.0M (hard stop 5.0M); CP1 per-job hard stop
820,000 held. 1 worker run.
