# M120 — laser telegraphs as fork hazards on Stages 5/6 (lane B, LONG run 1 of ≤ 2)

Brief: `claude/taisei-rsi-worker-brief-20261213.md` (supervisor Cycle 82). The M120 text is brief 20261212-f "M120" verbatim, plus one Cycle-82 report-only addition (held-out coverage).

## Step 0 declaration (committed BEFORE any step-0 metric)

- **New opt-in module `research/rsi/tti_fork_tele.py`.** It is pure and observation-only, with an AST no-oracle test in `test_tti_fork_tele.py`. No pinned file is edited, and lane A's `tti_fork2.py` is not used.
- **What it computes:** v1 unchanged, plus the visible telegraph of every not-yet-active laser as a hazard.
- **Activation rule, from Taisei's `laser_charge` at the locked upstream commit:**
  - The charge delay and target width are task arguments and are not exported, so **no warm-up timer is observable**.
  - Per the brief, the telegraph is therefore treated as a hazard over the whole horizon.
  - The hazard only lasts while `age + t < death_time − 12`, the laser's remaining active life.
  - A laser counts as a telegraph only while `age < death_time − 20` (not yet discharging; this also excludes cleared lasers).
- **Contact rule:** the player is within capsule radius R of a segment, or the player's per-frame motion line crosses the segment (Taisei's anti-phasing rule).
- **Family:** R ∈ {2, 4, 6} px (members `tele_r2`, `tele_r4`, `tele_r6`).
- **Step-0 script:** `research/rsi/m120_step0_select.py`. Its declaration is `step0/declaration.json`, with the script and module sha256s.
- **DEATHS sample:** the M118 S5+S6 laser life losses of primary class A or C: **64 deaths** (S5 A 17 + C 21, S6 A 23 + C 3) in 39 episodes.
- **GUARD sample:** M119's guard (M100 s3e + M98 s1h, 24 episodes, 318,976 decisions).
- **HELD-OUT sample (report only):** M115 CP1 LATE s5e 141002–141003 and s6e 141102–141103 × 3 lineages = 12 episodes. Their deaths are classified with M118's pure functions.
- **Metrics:** coverage at k−5 (held played action, hit within 30), and the guard new-alarm rate.
- **Selection rule:** among members with rate ≤ 2.0 %, the highest coverage wins; ties go to the lower rate, then the smaller R.
- **Gate:** selected coverage ≥ 0.30, else M120 is FALSIFIED at step 0.
- **Budget:** DEATHS + GUARD = 736,621 decisions (line 1.2M); HELD-OUT = 188,381 (line 0.4M).
- **Plumbing smoke** (outside every sample; plumbing only, no member compared): `smoke/`, M115 CP1 LATE 48500 s6e 141104, 19,872 decisions, all v1 checks passed.
- Note: M119's plumbing smoke (fork2) used M115 CP1 LATE 48600 s5e 141002, one of the held-out episodes here. No M120 metric was computed on it before this declaration.
