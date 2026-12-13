# M125 — decouple the M98 Bomb rule from the combined fork (lane A)

Brief `claude/taisei-rsi-worker-brief-20261213-e.md`, lane A §2 (supervisor Cycle 87). **Triggered** by M123 CP2
(T-20261128-412: ARM S4N genuine dev clears 32 < 39; H123 FALSIFIED, T-20261128-413).

**H125:** under the comb fork the M98 rule Bomb fires far more often (M123 S4N val 28 vs 3, dev 61 vs 19; M121 S6E
125 vs 22) and empties the stock (M123 S4N dev: stock empty at death 21 vs 6). Feeding the rule trigger the v1 TTI (as
REF does) while the shield still chooses moves on the comb TTI keeps the perception gain without the Bomb overspend.

## What the rule reads (identified in code; `checks/checks.json` → `rule_inputs`)

The pinned M98 child (`m98_shield_bomb.py` f40ef906…) wraps the S30F guard in `tti_shield_bomb.BombGuard`
(c3c14a5b…), looked up when the guard is built: `return tsb.BombGuard(orig(cap, h, fb), state)`. M112's learned
layer has already replaced `tsb.BombGuard` with its `LearnedBombGuard` subclass by then. `BombGuard.__call__` calls the
inner guard, takes `row = self.inner.rows[-1]` = `[move, action, override, t_chosen, t_new, fallback]` and requests a
Bomb iff `bomb_rule(row[5], row[4], stock, active)` (fallback AND t_new ≤ 10 AND stock > 0 AND no Bomb active). Under
M121's `install_comb` that row comes from `tti_shield_ext.shield_action_ext` on the **comb** TTI. The policy's own input
never contains the comb TTI.

## Arms (B89-COMBO stack, 20k cap, deterministic; lineages 48500 / 48600 / 48700)

- **ARM1** = M123 ARM: B89-COMBO + `m121.install_comb` (comb fork for the shield's move choice AND the rule).
- **ARM2** = the same + `install_decouple`:
  - a `CombGuard` subclass also evaluates the unchanged `shield_action_ext` on the policy's own observation (v1 TTI)
    with the same masked logits, move, h and fallback (exactly REF's evaluation in that state) and stores that row in
    `rule_rows`;
  - a subclass of M112's `LearnedBombGuard`, for each call, hands the unchanged pinned BombGuard a view of the inner
    guard whose `rows[-1]` carries the v1 `(t_new, fallback)`. So the rule reads v1, moves stay comb, the learned layer
    is unchanged, and the stored shield rows are the comb rows.
  - Record `<prefix>.dec.json`: both rule outcomes per decision, disagreements, first disagreement.
- **V1D** (step 0 identity only) = ARM2 with `tti_fork_comb.first_hit` replaced by v1 frames (M123 `install_v1chk`).

Driver `research/rsi/m125_bomb_decouple.py`: a thin wrapper over pinned `m123_comb_frontier.py` 53663715… (M112
binding, REF dev locations, `install_v1chk`, primary CP2 rule), `m121_combined_fork.py` 4c46d14c… and
`m112_b89_combo.py` 4f580ac7…. No pinned file edited. Tests `test_m125_bomb_decouple.py`.

## Seeds (lane A block 150000–159999; this task 153000–153999, scanned free)

CP1 val S4N (Stage 4 Normal) 153000–153015, S3H (Stage 3 Hard) 153100–153107. Pipeline 153990 (S4N) / 153991 (S3H),
step 0 only. Dev 42152–42167 only in CP2 (ARM2 only). The brief named the exact non-seed ledger text 153379: it is
inside the number `1533791.7` (T-20261128-378 `metrics.cp2_launch.projection.48600`); the scan's 6-digit token rule
does not match it, so nothing needed excusing (disclosed).

## Criteria (brief 2026-12-13-e, verbatim in substance)

- **CP1** (val, ARM1 vs ARM2, 144 eps): ratio = Σ ARM2 / Σ ARM1 value per stage.
  - PASS iff S4N ≥ 1.04 AND S3H ≥ 0.97 AND ARM2 S4N rule Bombs < ARM1 (confirmed Bombs whose source includes the
    rule: M112 `bomb_sources` rule + both).
  - Unambiguous (self-continue) iff PASS AND S4N ≥ 1.08 AND S3H ≥ 1.00.
  - **FALSIFIED iff S4N < 1.00.** Else stop and wake the supervisor.
- **CP2** (dev, ARM2 only, S1L / S4N / S3H, 144 eps) vs the committed B89 REF dev files (40 / 39 / 8 = 87), M123
  primary criteria verbatim: SUPPORTED iff ≥ 93/144 AND no stage loses > 2 AND pooled ≥ 1.02 AND all ARM2 clears
  genuine AND lowest-seed clear of each improved stage replays digest-equal; FALSIFIED iff clears ≤ 87; else
  INDETERMINATE.
- Budget ≤ 4.5M decisions, hard stop 5.4M; jobs ≤ 330 min.

## Step 0 — checks PASS (`checks/checks.json`; local, 2 cores, pinned math env; library e509c624…, validate PASS)

- Pins (m123 53663715…, m121 4c46d14c…, m112 4f580ac7…, tti_fork_comb 6711c4e3…, tti_shield_ext 4690b012…,
  tti_shield_bomb c3c14a5b…, m98 f40ef906…); model gates (B89 sha = M112 pin = M106 manifest) ok; REF dev manifests
  intact; rule-input source checks true; seed block 153000–153999 free (70,256 seed integers, no ledger hit).
- **V1D identity:** ARM2 wrapper with v1 frames (S4N, 48600 / 42152) == the committed M113 CP2 B89 dev episode on every
  field (report, trace, shield rows, Bomb / learned / m97obs / stage records; 16,071 frames, cleared). Its dec record:
  0 rule disagreements, 0 differing rule inputs.
- **ARM1 vs ARM2** (lineage 48600, pipeline seeds): identical trace and comb shield rows through the first decision
  whose rule outcome differs between the v1 and comb inputs (S4N d* = 1530, first trace divergence 1531; S3H d* =
  12801, divergence 12874). On S4N 153990 the comb inputs would have fired the rule at 72 decisions, the v1 inputs at
  1; S3H 7 vs 3. Both arms clear both pipeline seeds; stage / difficulty / learned / comb / dec records ok.
- ARM2 pipeline replays open-loop digest-equal (S4N 17,634 steps; S3H 17,807 steps).
- **Decisions 121,902** (≤ 200,000).
- **Attempt 1 (disclosed, `checks_attempt1/`):** the first decouple layer subclassed the pinned BombGuard directly
  and so bypassed M112's `LearnedBombGuard`; the three ARM2 / V1D children failed closed at decision 0 (M112's
  learned-skill check). The two ARM1 pipeline episodes completed (34,949 decisions). Charged conservatively at the
  budget's worst for the failed children: 94,994. Fixed by subclassing `LearnedBombGuard` (rule view above); checks
  re-run from scratch.

## Preregistration — T-20261128-414 (driver sha 80f66cbe…), before any CP1 episode

`SHA256SUMS.prereg` = this directory at the preregistration commit.

## CP1 (val, ARM1 vs ARM2) — H125 FALSIFIED (`cp1.json`; `recompute --cp cp1` reproduced) · ledger T-20261128-416 / -417

Spec `fanout/jobs/m125-cp1-20261214.json` → fan-out run **49141762332**: cp1-48500 Intel Xeon 6975P-C 91.2 min,
cp1-48600 AMD EPYC 9V74 98.3 min, cp1-48700 AMD EPYC 7763 129.6 min; 144/144 rc 0, nothing cut; **2,083,196 decisions**.

| stage | ARM1 comb mean (clears) | ARM2 decoupled mean (clears) | ratio |
|---|---|---|---|
| S4 Normal (48 eps / arm) | 17,761.21 (31) | 17,539.92 (28) | **0.988** |
| S3 Hard (24 eps / arm) | 11,758.29 (6) | 12,390.83 (8) | 1.054 |

- **S4N ratio 0.988 < 1.00 → FALSIFIED** (final; no CP2). All reported clears genuine.
- **The decoupling works as a mechanism:** S4N confirmed rule Bombs ARM2 17 vs ARM1 57 (learned 103 vs 94); Bomb
  stock empty at death 9 vs 29; life losses 92 vs 98. But S4N value and clears do not improve.
- Per lineage S4N mean ARM2 / ARM1: 48500 17,039 / 16,382; 48600 18,198 / 19,111; 48700 17,383 / 17,791. Clears
  11/8, 10/13, 7/10.
- S3H: rule Bombs 16 vs 22; clears 48700 5 vs 3.
- **M125 decisions 2,300,092** (checks 121,902 + attempt 1 charged 94,994 + CP1 2,083,196) ≤ 4.5M.
