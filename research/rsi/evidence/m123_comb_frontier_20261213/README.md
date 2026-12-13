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
