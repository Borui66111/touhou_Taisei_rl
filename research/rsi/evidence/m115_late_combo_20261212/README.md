# M115 — LATE-107 vs B89 as the BOMB-stack base on the Stage 5/6 frontier (lane B)

Brief `claude/taisei-rsi-worker-brief-20261212-c.md` rank 2 (supervisor Cycle 74). Eval only, no training.

**H115:** M111's late-stage exposure (learned-only S5+S6 1.73× over ARM-B-89) carries into the BOMB stack: LATE-107 +
S30F + M98 rule survives Stage 5/6 Easy longer and clears Stage 5 more often than B89-COMBO (M112 dev S5 7/48, S6 0/48),
without losing Stage 3 Normal.

## Driver — `research/rsi/m115_late_combo.py` (thin wrapper over pinned `m112_b89_combo.py` 4f580ac7…)

- Episode / replay children are M112's (pinned M98 child → M93 child 3e2b8383…, M97 observer dfb0df97…,
  tti_shield_bomb c3c14a5b… BombGuard(ExtGuard h 30, fallback) + make_bomb_env; M104 stage observer 3dac7351…; M105 30k
  rebinds acf74bbc…) with M112's learned-request layer (`install_learned`: own skill head unforced, executed Bomb =
  rule OR learned, evaluate's masked skill argmax checked at every decision, fail closed). No pinned file is edited.
- **Both arms are learned-Bomb policies**, so the learned layer is installed for both. `cmd_episode` is
  `m112.cmd_episode` with that one difference (same M112 calls in the same order). Inside M112's code `who_of` maps
  both M115 candidates to M112's learned-arm label (so `m112.load` requires a learned record for every episode); this
  file splits the arms with `who_of_arm`.
- Rebinds only (`bind()`): task / marks, out dir, stages and seeds, identities, scan block, job names, budgets,
  ME = this file, and the arm naming (cand, ALL_CANDS, WHO, model_path, committed_model_sha).
- New code: score-based CP1 / final rules (brief verbatim), compute over M112's `load` / `arm_report`, the runner loop
  (M112's queue: seed-major, per seed S5E → S6E → S3N, REF then ARM), `cp2-launch` (M112's `cp2_launch` with M115's
  constants), step 0, collect (manifests checked; CP2 replays of the lowest-seed ARM dev clear per cleared stage), seed
  scan. Tests: `test_m115_late_combo.py` (14), CI-registered; `fanout/plan.py` allowlist (additive `|=` lines).

**Arms (per lineage 48500 / 48600 / 48700), identical BOMB stack (S30F + pinned M98 rule, skill head unforced):**

| Arm | Model | sha256 (pinned = runner manifest) |
|---|---|---|
| REF = B89 | M106 ARM-B index-89, `fanout/results/m106-cp1-20261211/cp1-<p>/m106_bomb_of_<p>/cp2_model_phase89.pt` | M112's pins a64701f3 / 49891ff2 / e1cdcdd7 |
| ARM = LATE-107 | M111 ARM-L index-107, `fanout/results/m111-cp1-20261212/cp1-<p>/m111_late_of_<p>/cp2_model_phase107.pt` | 4672d401 / 8995cd24 / c3298e4a |

**Seeds (lane B block 141000–141999, scanned free):** val S5 Easy 141000–141007, S6 Easy 141100–141107 (30k cap, value
30,000 on a clear), S3 Normal 141200–141207 (20k cap); pipeline 141990–141999 (step 0 only, never counted); dev
42152–42167 only in CP2, only after an M115 CP1 measurement with `cp1_unambiguous` true. Sealed never; lane A's
137000–139999 never.

## Step 0 (before the preregistration; local, pinned math env; **PASS**) — `step0/step0.json`

122,315 decisions (limit 250,000). Local library e0845372… (build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim
PASS), torch 2.9.1 CPU, Python 3.13, `ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPAT ONEDNN_MAX_CPU_ISA=SSE41`.

- **Pins / models:** m112 4f580ac7…; all 6 model files equal their pinned sha256 and their runner manifests.
- **Seed scan 141000–141999:** free (48,965 files, 61,353 seed integers; no ledger seed keys). Two ledger text hits,
  T-20261128-288 and T-20261128-339 `141781`, are the numerator of the fraction 141781/16 = 8,861.31 (M87 ARM-71
  dev-mean threshold), not seeds; classified in the driver (`NON_SEED_LEDGER_HITS`) and reported.
- **REF identity (exact):** B89 through this binding reproduces the committed M112 CP1 B89 episodes (lineage 48600, AMD
  EPYC 7763 runner) on all three stages — report, decisions, value, cap, trace, shield rows, Bomb record, M97 observer
  and the learned record are identical: S5E 129001 (5,239 frames), S6E 129106 (2,686), S3N 129205 (9,202).
- **ARM pipeline (LATE-107 48600; never counted):** difficulty reported [1] / [1] / [2] and stage 5 / 6 / 3 at reset and
  every step; learned skill == evaluate's masked argmax at every decision (15,274 / 21,149 / 16,171 checked).
  - S5E 141990: game over at 15,274 frames (4 deaths); 3 learned-only Bombs confirmed natively + 1 rule Bomb (a
    death-bomb, confirmed).
  - S6E 141991: game over at 21,149 (3 deaths); 2 learned-only Bombs confirmed + 1 rule Bomb confirmed; 23 rule
    requests while dead (no-ops, as M105/M112).
  - S3N 141992: **cleared** at 16,171 (1 death), genuine; 2 learned-only + 1 rule Bomb confirmed.
  - → learned Bombs confirmed 7, rule Bombs confirmed 3 (both sources confirmed; no extra pipeline seed needed).
- **Replays (fresh process, open loop):** all three ARM pipeline episodes digest-equal (Bomb steps replayed).

## Preregistration (criteria verbatim from the brief)

| CP | Content | Pass |
|---|---|---|
| 1 | val × 3 lineages, 24 eps per stage per arm; S5E/S6E 30k, S3N 20k | score = mean(S5E ratio, S6E ratio) of 30k clear-as-cap means ARM/REF ≥ **1.08** AND S3N ratio ≥ 0.95. Unambiguous iff score ≥ 1.15 AND S3N ≥ 1.00 AND both S5/S6 ratios ≥ 1.00 |
| 2 | dev 42152–42167 × 3, both arms, three stages (48 per stage per arm) | — |

**SUPPORTED** iff CP2 score ≥ 1.10 AND S3N ≥ 0.95× AND ARM S5 genuine clears ≥ REF's AND every reported clear genuine AND
the lowest-seed ARM dev clear per cleared stage replays digest-equal. **FALSIFIED** iff CP1 or CP2 score < 1.00. Else
INDETERMINATE. First-capability rule (report): Stage 6 Easy counts as a first capability iff ARM ≥ 3/48 genuine dev
clears + replay. Ratio = ARM pooled mean value / REF pooled mean value per stage. A non-unambiguous CP1 pass stops for the
supervisor (G6). Report: clears, deaths, Bombs by source (learned / rule / both / dead-state no-ops), override rate, stay
share, boss phase at death.

**Budget:** ≤ 6.0M, hard stop 7.0M. Step 0 ≤ 250,000; CP1 3 jobs × per-job stop 1,281,000 (worst 1,280,720; nothing can
be cut). CP2 is launched only if decisions so far + 3 × CP2 per-job stop + 80,045 (replay reserve) ≤ 7,000,000, with
per-job stop = min(2,561,440, (7,000,000 − so far − 80,045) // 3) AND each lineage's projection 2 × (its CP1 decisions) ×
1.05 ≤ the per-job stop (M112's rule; margin 1.05 because M112's measured CP2/CP1 per job was 1.93–2.00); otherwise stop
for the supervisor.

## CP1 (val × 3 lineages) — **PASS, unambiguous; CP2 NOT launched: the preregistered CP2 budget check fails → stop for the supervisor**

Spec `m115-cp1-20261212` @ 515f5329 → fan-out run **48916599738**: cp1-48500 Intel Xeon 6975P-C 38 min, cp1-48600 AMD
EPYC 7763 61 min, cp1-48700 AMD EPYC 9V45 37 min; 144/144 episodes rc 0, nothing cut (per job 719,637 / 730,377 /
780,544 ≤ 1,281,000). Collected with manifests checked → `cp1.json`, `cp1/`; `recompute --cp cp1` → cp1_reproduced true.

| Stage (24 eps per arm) | REF = B89 mean | ARM = LATE-107 mean | ratio | genuine clears REF / ARM |
|---|---|---|---|---|
| S5 Easy 141000–141007 (30k) | 12,160.79 | **18,024.46** | **1.482** | 1 / **6** (ARM 1 / 2 / 3 per lineage) |
| S6 Easy 141100–141107 (30k) | 17,933.00 | 18,061.67 | **1.007** | 0 / 0 |
| S3 Normal 141200–141207 (20k) | 16,615.25 | 17,582.75 | **1.058** | 16 / 16 |

**Score = mean(S5E, S6E) = 1.2447** ≥ 1.08 ✔; S3N 1.058 ≥ 0.95 ✔ → PASS. Unambiguous: score ≥ 1.15 ✔, S3N ≥ 1.00 ✔,
S5E ≥ 1.00 ✔, S6E 1.007 ≥ 1.00 ✔ → **PASS_UNAMBIGUOUS**. Every reported clear genuine (6 + 1 S5E, 16 + 16 S3N).

**CP2 launch check (preregistered, `cp2_launch.json`): FAIL.** Used so far 2,352,873 (step 0 122,315 + CP1 2,230,558) →
per-job stop = (7,000,000 − 2,352,873 − 80,045) // 3 = **1,522,360**; projections 2 × CP1 × 1.05: 48500 1,511,238 ✔,
48600 1,533,792 ✘, **48700 1,639,142 ✘** → stop for the supervisor (no dev episode played). A full CP2 is expected to
cost ≈ 2 × 2.23M ≈ 4.4–4.6M, i.e. M115 total ≈ 6.8–7.0M against the 7.0M hard stop.

Report:
- S5E per lineage, ARM vs REF means: 15,612 / 17,828 / 20,634 vs 9,811 / 15,099 / 11,572 (ARM ahead on all three).
  Deaths 72 vs 75. Life-loss rows (`boss_at_death`): ARM 70 of 80 boss-active, median k 12,487; REF 43 of 77,
  median k 6,185 — LATE-107 gets through the mid-stage and dies in the Stage 5 boss fight (phases 0–6).
- S6E: ratio 1.007, per lineage 16,808 / 18,472 / 18,905 vs 19,291 / 14,433 / 20,075 (mixed). No clear; no episode alive
  at the 30k cap. Life-loss rows at final-boss phases ≥ 8: ARM 33 of 74, REF 29 of 75; median k 15,456 vs 13,374.
- S3N: 16 vs 16 clears (ARM 6 / 3 / 7, REF 4 / 5 / 7); means 18,278 / 15,197 / 19,273 vs 14,584 / 16,643 / 18,618.
- Bombs (natively confirmed, learned / both / rule; dead-state no-ops in brackets): S5E ARM 63 / 10 / 25 vs REF 40 / 8 /
  36; S6E ARM 59 / 1 / 12 (rule requests while dead 83) vs REF 32 / 1 / 18 (105); S3N ARM 88 / 2 / 17 vs REF 74 / 2 / 18.
  ARM's S3N "both" rows: 138 steps with a learned AND a rule request, 2 confirmed (the rest during an active Bomb or
  while dead) — report only.
- Shield override rate ARM vs REF: S5E 4.0 % vs 5.3 %, S6E 4.8 % vs 7.0 %, S3N 3.1 % vs 3.7 %. Stay share 0.644 / 0.790 /
  0.709 vs 0.672 / 0.772 / 0.672 (no freeze).

**Decisions M115:** step 0 122,315 + CP1 2,230,558 = **2,352,873** (≤ 6.0M; hard stop 7.0M).

## Amendment A (supervisor Cycle 76, brief claude/taisei-rsi-worker-brief-20261212-d.md rank 1) — CP2 with REF reused

Committed before any M115 dev episode; ledger experiment_plan "M115 Amendment A" (cites M115, prereg T-20261128-374,
CP1 T-20261128-378). **Criteria unchanged** (prereg T-374): SUPPORTED iff CP2 score = mean(S5E, S6E ratio) ≥ 1.10 AND
S3N ≥ 0.95× AND ARM S5 genuine clears ≥ REF's AND every reported clear genuine AND the lowest-seed ARM dev clear per
cleared stage replays digest-equal; FALSIFIED iff score < 1.00; else INDETERMINATE.

Quoted from the brief: "Fix: halve CP2 cost instead of raising the budget. M115's REF (B89 = ARM-B-89 in the identical
BOMB stack) has ALREADY been played on exactly the CP2 configuration (dev 42152–42167 × 3 lineages; S5E/S6E 30k, S3N
20k) as M112 CP2's B89 arm, and M115 step 0 showed REF identity exact vs committed M112 episodes."

What changes (code: `m115_late_combo.py`; tests `AmendmentA` in `test_m115_late_combo.py`):
1. **CP2 gate:** the pinned `m112.cp2_gate` with M115's rebound mark `'M115 Amendment A'` opens on T-378 (cp1_pass) +
   this event (`test_cp2_gate_amendment_a`). No gate code change.
2. **Identity gate** (`cp2-identity`, before any ARM dev episode): REF (`m106_bomb_of_48600`) on dev seed 42152, one
   episode per stage, through this file's episode child; report, decisions, value, cap, model sha, guard rows, trace,
   shield rows, Bomb record, learned record, M97 observer final and M104 stage record must equal
   `fanout/results/m112-cp2-20261212/cp2-48600/cp2/<g>/m106_bomb_of_48600/bomb/42152.*` → `cp2_identity/identity.json`.
   All equal → **REF dev = the 144 committed M112 CP2 B89 episodes** (read only; every line of the three M112 runner
   SHA256SUMS checked first; loaded with M112's own integrity checks under task `M112`; test `test_ref_dev_reuse`
   reproduces the supervisor recount S5E 15,448.81 / S6E 16,813.08 / S3N 15,264.85). A confirmed mismatch (after a
   same-CPU-family runner re-run) → stop; the brief's fallback (REF also on dev, M115 hard stop 7.2M) needs its own launch.
3. **CP2 runner:** ARM = LATE-107 only, 48 dev episodes per lineage (seed-major), one job per lineage; refuses to start
   without a passing `identity.json`; per-job stop = the ARM-only worst case **1,280,720** (≤ (7,000,000 − 2,352,873 −
   80,045) // 3 = 1,522,360), so nothing can be cut.
4. **Compute / collect:** ARM from M115's dev runs, REF from the M112 files; collect replays the lowest-seed ARM genuine
   dev clear per cleared stage (M97 observer, open loop). Rules unchanged.

Budget: identity ≤ 80,045 + ARM ≤ 3 × 1,280,720 + replays ≤ 80,045 → worst 6,355,123 ≤ 7.0M hard stop; expected ≈ 4.8M.

### Amendment A identity gate — PASS (`cp2_identity/identity.json`)

REF `m106_bomb_of_48600` on dev seed 42152 through the M115 episode child (local Intel Xeon, pinned math env
ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41; library dae3a05b…, validate_rebuilt_sim PASS)
vs the committed M112 CP2 episodes (M112 runner cp2-48600, AMD EPYC 9V45; manifest checked): **S5E, S6E and S3N all
equal** — report, decisions, value, cap, model sha, guard rows, trace, shield rows, Bomb record, learned record, M97
observer final, M104 stage record. 22,386 decisions. → REF dev = the 144 committed M112 CP2 B89 episodes. CP2 spec
`fanout/jobs/m115-cp2-20261212.json` (ARM only, 3 lineage jobs, per-job stop 1,280,720).

## CP2 result under Amendment A — **H115 SUPPORTED** (`cp2.json`; `recompute --cp cp2` → cp2_reproduced true)

ARM = LATE-107 dev runs: spec `m115-cp2-20261212` → fan-out run **48929267873** (cp2-48500 AMD EPYC 9V45 41 min,
cp2-48600 Intel 6973P-C 44 min, cp2-48700 Intel 6975P-C 45 min; 144/144 rc 0, nothing cut). REF = the 144 committed
M112 CP2 B89 dev episodes (manifests checked; identity gate PASS above). 20k/30k clear-as-cap means:

| Stage (48 eps per arm, dev 42152–42167 × 3) | REF = B89 | ARM = LATE-107 | ratio | genuine clears REF / ARM (ARM per lineage) |
|---|---|---|---|---|
| S5 Easy (30k) | 15,448.81 | **17,462.00** | **1.1303** | 7 / **11** (8 / 1 / 2) |
| S6 Easy (30k) | 16,813.08 | 18,294.50 | **1.0881** | 0 / 0 |
| S3 Normal (20k) | 15,264.85 | **17,864.02** | **1.1703** | 24 / **36** (14 / 8 / 14) |

Conditions: **score = mean(S5E, S6E) = 1.1092 ≥ 1.10** ✔ (margin 0.009); S3N 1.170 ≥ 0.95 ✔; ARM S5 clears 11 ≥ REF 7
✔; every reported clear genuine (11 + 7 S5E, 36 + 24 S3N) ✔; lowest-seed ARM dev clears replay open-loop digest-equal:
**S5E 42152/48500** (17,094 steps, won, 2 deaths, 4 Bombs) and **S3N 42152/48500** (17,096 steps, won, 2 deaths, 3 Bombs)
✔ → **SUPPORTED**. S6 first-capability rule (ARM ≥ 3/48): not met (0).

Report: per-lineage means ARM vs REF — S5E 22,754 / 14,555 / 15,077 vs 13,763 / 15,495 / 17,088 (ARM ahead only on
48500, which also holds 8 of ARM's 11 S5E clears); S6E 19,809 / 15,091 / 19,984 vs 17,616 / 15,140 / 17,683; S3N 18,867 /
15,617 / 19,108 vs 14,972 / 14,859 / 15,964 (ahead on all three). Shield override rate ARM vs REF: S5E 3.9 % vs 5.0 %, S6E
5.4 % vs 6.0 %, S3N 3.1 % vs 3.7 %. Natively confirmed Bombs ARM (learned / both / rule) S5E 121 / 11 / 39, S6E 107 / 2 /
32, S3N 173 / 7 / 40 vs REF 81 / 14 / 95, 52 / 2 / 36, 142 / 2 / 37 — LATE-107 relies more on its own learned Bombs and
less on the rule. No episode alive at the 30k cap.

**Decisions M115:** step 0 122,315 + CP1 2,230,558 + identity 22,386 + CP2 (ARM) 2,330,396 + replays 34,190 =
**4,739,845** (≤ 6.0M budget; hard stop 7.0M).
