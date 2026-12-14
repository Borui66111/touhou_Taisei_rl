# M123 — combined perception fork in the B89-COMBO stack on S1 Lunatic / S4 Normal / S3 Hard (lane A, LONG run 1 of ≤ 2)

Brief `claude/taisei-rsi-worker-brief-20261213-d.md`, lane A (supervisor Cycle 85). Driver `research/rsi/m123_comb_frontier.py`
(thin wrapper; tests `research/rsi/test_m123_comb_frontier.py`). Eval only, no training.

**H123:** replacing the v1 fork with the combined fork (`tti_fork_comb`: fork2 fd2_m0 + tele_r6, per-action min first hit)
inside the B89-COMBO stack raises genuine dev clears on S3H + S1L + S4N.

## Arms (deterministic, 20k cap, stage + difficulty checked at reset and every step), lineages 48500 / 48600 / 48700

- **REF** = B89-COMBO exactly as M113 / M117: M106 ARM-B index-89 (`m106_bomb_of_<p>`, M112's pinned sha AND the M106
  runner manifest) + S30F (v1 fork) + pinned M98 Bomb rule + M112 learned-request layer (skill head unforced). This is
  M112's episode child unchanged.
- **ARM** = the same model and stack (`m123_comb_of_<p>`) + `m121_combined_fork.install_comb(prefix, True)` (pinned
  m121 4c46d14c…, imported, not copied): the S30F guard feeds the unchanged `tti_shield_ext.shield_action_ext` a copy of
  the observation with the 18 TTI entries from `tti_fork_comb` (6711c4e3… → tti_fork2 3e2597d1…, tti_fork_tele
  93599bb2…); v1 recompute == policy TTI every 10th decision (fail closed); record `<prefix>.comb.json`.
- **V1C** (step 0 only): the ARM wrapper with `tti_fork_comb.first_hit` replaced, in that process only, by v1's frames →
  must equal REF exactly.
- Binding isolation: m113 / m117 / m121 rebind M112's module names at import; this driver snapshots M112's namespace
  right after importing it, restores it after the other imports and rebinds for M123 only (tested).

Pins (full sha256, checked at import): m112 4f580ac7…, m113 11552eb2…, m117 af9fcfd1…, m121 4c46d14c…, tti_fork_comb
6711c4e3…, tti_fork2 3e2597d1…, tti_fork_tele 93599bb2…; prefixes tti_shield_ext 4690b012, oracle_lookahead 558d2791,
tti_shield_bomb c3c14a5b, m98 f40ef906. No pinned file edited.

## Seeds

Lane A block 150000–159999 (brief -d); this task 152000–152999 only (scan: free, 68,451 seed integers, no ledger text
hit in the block). Val S1L 152000–152007, S4N 152100–152107, S3H 152200–152207; pipeline 152990 / 152991 / 152992 (ARM,
step 0 only). Dev 42152–42167: REF + V1C only as identity re-runs of the committed 48600 / 42152 episodes (step 0); ARM
only in CP2 after an unambiguous CP1 pass (or an M123 Amendment A). No sealed seed.

## Step 0 checks — PASS (`checks/checks.json`; 136,852 decisions ≤ 250,000; local Intel Xeon 2 cores, pinned math env ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT / ONEDNN_MAX_CPU_ISA=SSE41; library 75f9b6d0… from build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU, Python 3.13.18)

- Pins and model gates (B89 sha = M112 pin = M106 runner manifest, all lineages); REF dev manifests (M113 CP2, M117 CP2,
  3 lineages each) intact; seed block 152000–152999 free.
- **REF identity exact** (every report / trace / shield / Bomb / learned / M97 / stage field; no fork record) vs the
  committed B89 dev episodes 48600 / 42152: S1L (M113 CP2; clear, 12,848 frames, 4 Bombs), S4N (M113 CP2; clear,
  16,071 frames, 3 Bombs), S3H (M117 CP2; clear, 17,305 frames, 8 Bombs).
- **V1C exact**: the ARM wrapper with v1 frames reproduces the committed S1L episode on every field; its comb record has
  guard ≠ v1 on 0 of 12,848 decisions and 1,285 sync checks.
- **ARM pipelines** (48600, comb record ok, sync checks every 10th decision, difficulty == [d] and stage ok every step,
  learned skill == evaluate's masked argmax at every decision): S1L 152990 clear 12,959 frames (2 deaths, Bombs rule 2 /
  learned 2 confirmed, guard ≠ v1 on 304 decisions, telegraph seen on 392); S4N 152991 clear 17,002 frames (1 death;
  rule 1 / learned 4); S3H 152992 8,929 frames, game over (3 learned Bombs). Open-loop replays digest-equal 3/3.

## Preregistration (ledger `M123 preregistration`; criteria = brief 2026-12-13-d, verbatim in substance)

- **CP1 (val, both arms):** S1L 152000–152007, S4N 152100–152107, S3H 152200–152207 × lineages 48500 / 48600 / 48700 ×
  2 arms = 144 eps (3 runner jobs, per-job stop 961,000 ≥ worst 960,720). Value = 20,000 if cleared else alive frames;
  pooled = Σ ARM / Σ REF over all 72 pairs; stage ratio likewise.
  - PASS: pooled ≥ 1.03 AND every stage ratio ≥ 0.97 AND ARM genuine clears ≥ REF genuine clears − 2.
  - Unambiguous (self-continue to CP2): pooled ≥ 1.06 AND every stage ≥ 1.00 AND ARM clears ≥ REF clears.
  - FALSIFIED: pooled < 1.00. Anything else: stop and wake the supervisor (a non-unambiguous pass also stops).
- **CP2 (dev 42152–42167, ARM only, 144 eps):** REF = committed M113 CP2 B89 (S1L 40/48, S4N 39/48) and M117 CP2 B89
  (S3H 8/48) dev files (recounted here: 40 / 39 / 8 = 87; identity gated above).
  - **SUPPORTED** iff ARM pooled genuine dev clears ≥ 93/144 AND no stage loses > 2 clears vs REF AND pooled dev value
    ratio ≥ 1.02 AND every ARM reported clear genuine; the lowest-seed ARM clear of each stage that improved replays
    open-loop digest-equal.
  - **FALSIFIED** iff CP1 pooled < 1.00 or CP2 ARM clears ≤ 87. Otherwise INDETERMINATE.
- Report only: per stage and lineage override rate, guard ≠ v1 share, telegraph-seen share, confirmed Bombs rule /
  learned per arm, killer class per life loss (M93 fatal classifier), boss phase at death.
- Budget ≤ 5.0M decisions, hard stop 6.0M; CP2 launched only if `cp2-launch` passes (used + 3 × per-job stop + replay
  reserve 60,045 ≤ 6.0M and each lineage's projection 2 × ARM CP1 decisions × 1.05 ≤ the per-job stop). Jobs ≤ 330 min.
- `SHA256SUMS.prereg` = this directory at the preregistration commit.

## CP1 (val, both arms) — MISS_STOP (`cp1.json`; `recompute --cp cp1` reproduced)

Spec `fanout/jobs/m123-cp1-20261213.json` → fan-out run **49107210306**: cp1-48500 AMD EPYC 9V45 49.9 min,
cp1-48600 AMD EPYC 7763 81.8 min, cp1-48700 AMD EPYC 7763 86.1 min; 144/144 rc 0, nothing cut; **1,880,949 decisions**.

| stage | REF B89-COMBO mean (clears) | ARM comb mean (clears) | ratio |
|---|---|---|---|
| S1 Lunatic | 18,961.04 (22/24) | 20,000.00 (24/24) | 1.055 |
| S4 Normal | 17,957.04 (15/24) | 17,012.17 (12/24) | **0.947** |
| S3 Hard | 9,787.00 (2/24) | 12,527.04 (8/24) | 1.280 |
| pooled (72 pairs) | 1,120,922 Σ | 1,188,941 Σ | **1.061** |

Genuine clears ARM 44 vs REF 39 (all 83 reported clears genuine). **S4N stage ratio 0.947 < 0.97 → not a PASS;
pooled ≥ 1.00 → not FALSIFIED → MISS_STOP** (stop and wake the supervisor; no CP2 / no dev ARM episode).

Per lineage (ARM / REF mean value; clears):
- S1L: 48500 20,000 / 20,000 (8 / 8); 48600 20,000 / 18,755 (8 / 7); 48700 20,000 / 18,128 (8 / 7).
- S4N: 48500 16,675 / 15,842 (4 / 2); **48600 15,745 / 19,441 (3 / 7)**; 48700 18,616 / 18,588 (5 / 6).
- S3H: 48500 9,200 / 8,522 (1 / 0); 48600 12,297 / 10,499 (2 / 1); 48700 16,084 / 10,340 (5 / 1).

Report only (mechanism, pooled; per lineage in `cp1.json` → `mechanism`):
- Override rate ARM / REF: S1L 4.25 / 3.47 %, S4N 5.43 / 4.58 %, S3H 7.55 / 6.12 %. Guard ≠ v1 on 1.5 / 0.85 / 2.2 % of ARM
  decisions; telegraph seen on 3.0 / 1.75 / 1.6 %.
- Confirmed Bombs rule / learned / both: S1L ARM 45 / 42 / 0 vs REF 25 / 38 / 5; **S4N ARM 28 / 47 / 0 vs REF 3 / 47 / 0**;
  S3H ARM 26 / 70 / 1 vs REF 13 / 78 / 1 (the comb fork's longer hazard set triggers the M98 rule more often, as in M121).
- Life losses ARM / REF: S1L 25 / 34, S4N 54 / 46, S3H 62 / 71. Killer class (M93 fatal classifier) bullet-only /
  laser-proximate / both / neither: S4N ARM 39 / 5 / 2 / 8 vs REF 33 / 0 / 1 / 12; S3H ARM 37 / 5 / 6 / 14 vs REF
  40 / 12 / 11 / 8. S4N deaths outside a boss fight ARM 14 vs REF 5; Bomb stock empty at death S4N 13 vs 6.

## Amendment A (run 2 of ≤ 2) — CP2 after the CP1 miss (ledger T-20261128-410, before any dev ARM episode)

Supervisor Cycle 87, brief `claude/taisei-rsi-worker-brief-20261213-e.md` lane A §1 (G6 rule 3, first miss). Cites
prereg T-20261128-406 and CP1 T-20261128-407.

- **Primary criteria: unchanged, verbatim from T-406** (≥ 93/144 genuine dev clears AND no stage loses > 2 clears vs
  REF AND pooled dev value ratio ≥ 1.02 AND every ARM reported clear genuine AND lowest-seed clear of each improved
  stage replays digest-equal → SUPPORTED; FALSIFIED iff CP2 ARM clears ≤ 87; else INDETERMINATE).
- **Secondary, stage-scoped claims (new; stack choice fixed from CP1 val, never from dev):** comb fork for S3H and S1L
  only, S4N keeps v1 (report only).
  - S3H: SUPPORTED iff ARM S3H genuine dev clears ≥ 12/48 (REF 8) AND S3H dev value ratio ≥ 1.05 AND lowest-seed ARM
    S3H clear replays digest-equal.
  - S1L: SUPPORTED iff ARM S1L genuine dev clears ≥ 43/48 (REF 40) AND S1L dev value ratio ≥ 1.00 AND lowest-seed ARM
    S1L clear replays digest-equal.
  - Otherwise NOT_SUPPORTED (no falsification claim).
- **Code change (disclosed; driver d0accdd2… → 53663715…):** the pinned `m112.cp2_gate` opens only on a CP1 event with
  `cp1_pass` true, which this MISS does not have (run 1's note "no driver change" was wrong). `m123.cp2_gate`, bound
  into M112, keeps the pinned gate first, else opens on the first M123 CP1 measurement that is not FALSIFIED followed by
  an `M123 Amendment A` experiment_plan citing it. `secondary_rule` adds the stage-scoped verdicts to `cp2.json`;
  `recompute` checks `rule` and `secondary`. Tests: `test_m123_comb_frontier.AmendmentA` (3 tests).
- `cp2-launch`: ok, per-job stop **960,720**, used 2,017,801; projections 633,828 / 653,909 / 732,890 ≤ stop.

## CP2 (dev, ARM only) — H123 FALSIFIED (`cp2.json`; `recompute --cp cp2` reproduced) · ledger T-20261128-412 / -413

Spec `fanout/jobs/m123-cp2-20261213.json` → fan-out run **49122227877**: cp2-48500 AMD EPYC 9V45 72.8 min,
cp2-48600 Intel Xeon Platinum 8573C 112.5 min, cp2-48700 AMD EPYC 9V45 72.3 min; 144/144 rc 0, nothing cut;
**1,912,374 decisions**. Collect + replays local (library e509c624…, validate_rebuilt_sim PASS); replays 47,082 steps.

| stage | REF B89-COMBO dev mean (clears) | ARM comb dev mean (clears) | ratio |
|---|---|---|---|
| S1 Lunatic | 18,274.98 (40/48) | 17,682.40 (38/48) | 0.968 |
| S4 Normal | 18,820.44 (39/48) | 18,106.15 (32/48) | **0.962** |
| S3 Hard | 10,735.98 (8/48) | 11,861.21 (11/48) | 1.105 |
| pooled | 2,295,907 Σ | 2,287,188 Σ | **0.996** |

- REF dev recount 40 / 39 / 8 = 87 (= brief). All 81 ARM reported clears genuine. Lowest-seed ARM clears replay
  open-loop digest-equal: S1L 42152/48500, S4N 42152/48600, S3H 42154/48500.
- **Primary:** ARM 81 < 93; S4N loses 7 (> 2); pooled 0.996 < 1.02 → **ARM clears 81 ≤ 87 → FALSIFIED.**
- **Secondary (Amendment A):** S3H 11 < 12 (ratio 1.105 ≥ 1.05, replay ok) → **NOT_SUPPORTED**; S1L 38 < 43, ratio
  0.968 → **NOT_SUPPORTED**.
- Per lineage clears ARM / REF: S1L 10/14, 16/14, 12/12; **S4N 10/12, 13/15, 9/12** (all down); S3H 2/2, 5/3, 4/3.
- Mechanism (report only, pooled): **S4N confirmed rule / learned Bombs ARM 61 / 85 vs REF 19 / 78**; life losses
  95 vs 78; Bomb stock empty at death 21 vs 6; deaths outside a boss fight 24 vs 17; override 5.31 vs 4.77 %.
  S1L rule Bombs 75 vs 49, stock empty 3 vs 13; S3H rule 45 vs 30, override 7.48 vs 5.73 %.
- **M123 decisions 3,977,257** (checks 136,852 + CP1 1,880,949 + CP2 1,912,374 + replays 47,082) ≤ 5.0M.
- M125 (Bomb-rule decoupling) is triggered: ARM S4N genuine dev clears 32 < 39.
