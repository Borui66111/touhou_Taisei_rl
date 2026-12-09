# M81 (G6 LONG, lane B) — test-time TTI shield on the student's own observation

Brief: `claude/taisei-rsi-worker-brief-20261209-d.md` task M81 (rank 3, supervisor Cycle 48; lane B, local cores while
M80's runners work). Code: `research/rsi/tti_shield.py` (the shield; pure, imports only `math`),
`research/rsi/m81_tti_shield.py` (driver), tests `research/rsi/test_m81_tti_shield.py`. No core module changed.

## Preregistration (whole task; written before any CP1 / CP2 data)

**Hypothesis H81 (brief, verbatim):** Stage 3 deaths are dodge errors, not traps (M59). A fixed reflex layer that uses
only the policy's own TSKILL3 per-action first-hit predictions (the schema the E28r children consume) — override the
student's action with the action of latest predicted first hit when the chosen action's predicted first hit is ≤ h
frames and some action predicts none within h (ties: student's logit order; wall mask kept) — cuts Stage 3 hits without
hurting Stage 1.

**Schema:** the E24 / E28r children consume TSKILL3 **v1** (m54._install → e23.install_tskill3; static lasers, exported
bullet velocities). The shield decodes x[552:570] = 1 − t/60 (t = first predicted hit frame 1..59; 0 = none within the
horizon; t = 60 also encodes as 0) for movement actions 0..17.
**Rule (fixed now):** a* = the policy's chosen action (argmax of its wall-masked logits); if t(a*) ≤ h and some valid
(unmasked) action predicts no hit within h, the shield plays the valid action of latest predicted first hit (no
predicted hit = latest), ties by the policy's logit order (higher first), then lower index; else a*. Skills NONE.

**Step 0 (fail closed) — PASS before this preregistration:** `tti_shield.shield_action(x, masked_logits, chosen, h)`
reads only the observation vector the policy consumed and the policy's own masked logits / chosen action. Tests: the
module's imports are exactly `math` (AST); no simulator / environment / fork / oracle names appear (AST); it runs on an
input vector that raises on any access other than indexing. At run time the harness (`ShieldGuard`, a
`torch_ppo.evaluate` movement_guard) captures the network's exact input tensor and output logits with a read-only
forward hook, applies the deployed wall mask with the same call evaluate uses, asserts that the policy argmax equals
evaluate's action (fail closed), and only then calls the shield.

| CP | Content | Pass (all) | Cost |
|---|---|---|---|
| 1 | Offline on M59's committed hit states (E24 children, k = 1/15/60, per-hit safe sets) + 400 random alive states from M59's committed episodes (`default_rng(8100)`). Choose h ∈ {8, 15, 30} by max shield-safe share at k = 15 subject to override rate ≤ 15 %; rule fixed in the prereg | at the chosen h: shield action ∈ safe set at k = 15 ≥ executed share + 0.15 (absolute); not lower than executed at k = 1 and 60; override rate on random alive states ≤ 15 % | ≤ 0.4M |
| 2 | Stage 3 Easy (10k cap) on fresh **115000–115015**, 3 E28r children, SHIELD vs NONE same seeds; report-only Stage 1 Normal (20k) on 115100–115107 both arms | SHIELD arm-mean alive ≥ 1.08 × NONE; ≥ 2/3 children improve; no child < 0.97×; Bombs 0 | ≤ 2.0M |
| 3 | Dev eval 42152–42167, SHIELD: Stage 3 Easy (vs M63 S16 arm mean 6,754.979) + Stage 1 Easy 20k guard + Stage 1 Normal report (vs 29/48, ΣD 94) | **SUPPORTED:** Stage 3 arm mean ≥ 1.08 × 6,754.979 = 7,295.38 and Stage 1 Easy clears ≥ 47/48 with deaths ≤ 24. **FALSIFIED:** CP2 or CP3 Stage 3 < 1.00× | ≤ 2.6M |

(The table is the brief's, verbatim.) Else INDETERMINATE. SUPPORTED → it is a student + obs-only shield (reported
separately from learned-only numbers); auditor before it counts; distillation of the shield into the student is the
follow-up.

**CP1 details (fixed now):** hit states = M59 `per_hit.jsonl.gz` rows of the three E24 candidates (72 hits; state s =
hit − k; a k whose M59 safe set is null (skipped) is excluded at that k: n = 72 / 71 / 69 at k = 1 / 15 / 60). Executed
= M59's committed executed action; it must equal the student's argmax recomputed in the replay at every planned state
(fail closed). Shares are over those n; "executed share" committed: 10/72, 38/71, 53/69. Alive pool = every decision
with pre-state alive in the 24 committed M54 E24 Stage 3 evaluation traces (3 candidates × dev seeds 42152–42159),
sorted (candidate, seed, decision); 400 drawn without replacement by `numpy.random.default_rng(8100).choice`. The
shield's inputs are recorded by replaying each committed trace (M57 replay: every pre / post row checked) in M54's
evaluation environment with the committed M54 model (sha256-checked). h* = argmax over h ∈ {8, 15, 30} of the
shield-safe count at k = 15 among h whose alive-state override rate ≤ 15 % (ties → smaller h); none eligible → CP1 FAIL.
PASS iff at h*: shield-safe count at k = 15 ≥ executed count + 0.15 × n; shield-safe count ≥ executed count at k = 1 and
k = 60; overrides ≤ 15 % of 400. Unambiguous (self-continuation, G7): each of these clears by ≥ 1 count.
**CP2 details (fixed now):** E28r children = M63's committed `e28r_s3ppo_of_<p>/model.pt` (sha256 vs M63 SHA256SUMS).
Episodes through `torch_ppo.evaluate` exactly as M54 / M61 evaluate (wall mask on, deterministic argmax, skills NONE,
reward preset v2.1 report-only, TSKILL3 v1), movement_guard = ShieldGuard(h*) in SHIELD, none in NONE; Stage 3 Easy
(difficulty 1) 10k cap; Stage 1 Normal (difficulty 2) 20k cap report-only. Episode value = alive frames, a 10k
truncation counts 10,000 (m61.episode_value); child mean over the 16 seeds; arm mean over the 3 children. Bombs =
evaluate's bomb attempts + confirmed uses (must be 0). Unambiguous: every condition clears by > 2 % relative (≥ 1
count for the improved-children count).
**CP3:** only after an unambiguous CP2 pass and a supervisor check of the disclosure below; dev seeds 42152–42167 as the
brief; Stage 1 Easy guard on the same 16 seeds per child (48 episodes).
**Mechanism (report):** overrides per episode, share of overrides followed by a hit within 60 decisions, hits by M54
fatal class (m7.classify_fatal), freeze / jitter (action-change rate vs NONE).
**Fallback (brief, verbatim):** CP1 FAIL → TSKILL3 predictions are not reliable enough to act on; next = learned
hit-predictor head trained on fork labels (not briefed). CP2 FAIL with CP1 PASS → offline safety does not transfer to
closed loop (report the override-induced hits).
**Seeds:** CP1 replays only committed dev-seed episodes (M59's states; no new dev-seed episode); CP2 115000–115015 /
115100–115107 (lane-B block 115000–115999, free: below); check seed 115500. Lane A's 104000–109999 untouched; no sealed seed.
**Budget:** M81 ≤ 5M (CP1 ≤ 0.4M, CP2 ≤ 2.0M, CP3 ≤ 2.6M), ≤ 2 worker runs, by 2026-12-12 18:00 SGT; hard stops enforced
by the driver's budget files.

**Disclosure for the supervisor (before any data):** M81 CP1 chooses h on states from dev seeds 42152–42159 (M59's
committed episodes, as the brief directs), and CP3 evaluates on dev seeds 42152–42167, which include them. The choice is
one of three values on different policies' (E24) states, and CP2 on fresh seeds is the independent closed-loop test,
but a strict reading of "never tune on evaluation seeds" would want h fixed on non-dev states. CP3 is not run in this
session without a supervisor decision on this point.

**Checks before this preregistration (`checks/`):** step 0 PASS (tests); block 115000–115999 free (seed scan); harness
check on check seed 115500 with E28r child 48500 (NONE 7,557 decisions / 3 deaths; SHIELD h = 15 twice bit-identical,
10,000 decisions, 0 deaths, 94 overrides — a single pipeline episode, not used by any criterion); CP1 replay pipeline
check on M59's committed episode e24_s3cur_of_48500 / 42152 up to its first hit (student argmax = executed at the 3
planned states; no shield statistic computed). One infrastructure failure (first NONE run crashed in the fatal
classifier after the episode; fixed, rerun, charged). Checks decisions 39,552.

## CP1 result — **FAIL (k = 15 margin)** → M81 stopped per the preregistration (G6: first miss → supervisor review)

`cp1/cp1.json` (`m81_tti_shield.py recompute` reproduces it from `cp1/states/` + `cp1/plan.json`), report-only
`cp1/mechanism.json`. 24 committed M59 student episodes replayed (162,722 decisions; every pre / post row checked;
student argmax = committed executed action at all 612 planned states).

| h | shield-safe k=1 (exec 10/72) | k=15 (exec 38/71) | k=60 (exec 53/69) | overrides on 400 alive states |
|---|---|---|---|---|
| 8 | 44 | 41 | 53 | 3 (0.75 %) |
| 15 | 46 | 43 | 54 | 6 (1.5 %) |
| **30 = h\*** | 45 | **44** | 56 | 19 (4.75 %) |

h* = 30 (max k = 15 count among h with override rate ≤ 15 %). At h*: k = 15 shield-safe **44/71 = 0.620 < executed
0.535 + 0.15 = 0.685 (needs ≥ 48.65 → 49) → FAIL**; k = 1 45/72 ≥ 10/72 (pass); k = 60 56/69 ≥ 53/69 (pass); override
rate 4.75 % ≤ 15 % (pass).

**Mechanism (report only, `cp1/mechanism.json`):** the shield never turned a safe executed action into an unsafe one
(0 broken at every h and k). It is late, not wrong: 15 decisions before the hit the student's chosen action predicts no
impact within 60 frames in **42 / 71** states (k = 60: 42 / 69), so the rule cannot act there; at k = 1 the chosen
action predicts a hit ≤ h in 52–56 / 72 states and the shield fixes **35 of 62** unsafe executed actions (h = 30; 31 of
them bullet-only fatal transitions). The unfixed k = 15 errors are mostly M54 bullet-only (24 / 33). TSKILL3 v1 (the
children's schema) extrapolates exported bullet velocities linearly with static lasers, so threats that change course
(e.g. PFLAG_NOMOVE bullets, whose exported velocity is 0 — corrected only in v1.1) are invisible until late (inferred,
not tested).
Pipeline-only note (not a criterion): on the check seed 115500 the closed-loop SHIELD (h = 15) episode survived the 10k
cap with 0 deaths where NONE died 3 times — the closed loop acts at every decision, including k = 1.
**Fallback (preregistered):** CP1 FAIL → TSKILL3 predictions are not reliable enough to act on; next = learned
hit-predictor head trained on fork labels (not briefed). CP2 / CP3 not run.
Decisions: checks 39,552 + CP1 162,722 = **202,274** of M81's 5M (CP1 line 0.4M).

## Run 2 addendum — continued under G6 rule 3 by the supervisor (Cycle 50); criteria unchanged; CP3 split added

Written before any CP2 or CP3 episode (brief `claude/taisei-rsi-worker-brief-20261209-e.md`, supervisor T-20261128-250;
ledger: one `experiment_plan` addendum event, parent T-20261128-246, required by the driver before `cp2` / `cp3` run).

- **Continuation:** "continued under G6 rule 3 by the supervisor (Cycle 50); criteria unchanged; CP3 split added". The
  CP1 first miss stands as recorded (T-20261128-247). CP2 and CP3 rules, seeds, h* = 30 and budgets are exactly the
  preregistered ones above (CP2 ≤ 2.0M hard stop; CP3 ≤ 2.6M; M81 ≤ 5M, 0.20M used).
- **CP3 split (supervisor, because h* was chosen on states from dev seeds 42152–42159):** SUPPORTED additionally needs
  the Stage 3 SHIELD arm mean on the 8 untouched dev seeds **42160–42167** ≥ 1.00 × the M63 E28r arm mean on those
  same 8 seeds. Recomputed now from M63's committed per-seed results (`m63_e28r_replicate_20261203/result.json`,
  candidates → eval_stage3 → per_seed, episode value = alive frames, 10k truncation = 10,000; `m81_tti_shield.m63_split_arm_mean()`):
  48500 [9470, 9321, 7498, 9037, 9610, 5313, 4099, 9041] → 7,923.625; 48600 [5555, 5300, 5294, 8933, 6801, 9047, 5550,
  5281] → 6,470.125; 48700 [5306, 7068, 5306, 4105, 5440, 7064, 8792, 8801] → 6,485.25; **arm mean 20,879 / 3 =
  6,959.667** (threshold, ≥). (Same file gives the S16 arm mean 6,754.979 used by the CP3 S3 condition.)
- **CP3 verdict (complete):** SUPPORTED iff CP3 Stage 3 SHIELD arm mean (dev 42152–42167) ≥ 1.08 × 6,754.979 =
  7,295.377 AND Stage 1 Easy 20k clears ≥ 47/48 with deaths ≤ 24 AND the split arm mean (42160–42167) ≥ 6,959.667 (and
  not FALSIFIED). FALSIFIED iff CP2 SHIELD/NONE < 1.00 or CP3 Stage 3 arm mean < 6,754.979. Else INDETERMINATE.
  Stage 1 Normal 20k on the same dev seeds = report vs 29/48, ΣD 94. CP3 runs only after an unambiguous CP2 pass
  (fail closed in `cmd_cp3`); dev-seed episodes are allowed only as CP3 SHIELD episodes (`episode --cp3`).
- **Mechanism additions (report only):** freeze / jitter = action-change rate over consecutive alive decisions and
  stay (action 0) share, SHIELD vs NONE; overrides followed by a fatal transition within 60 decisions; hits by M54
  fatal class (`trace_mechanism`, `mechanism_report`).
- **Code added (orchestration / report only; the shield, the episode harness and the CP2 rule are unchanged):**
  `cmd_cp3` / `cp3_compute` / `cp3_rule`, `m63_split_arm_mean`, `trace_mechanism` / `mechanism_report`, `addendum_id`,
  `episode --difficulty / --cp3`; tests `Run2Addendum` (3).

## CP2 result (run 2) — **PASS, unambiguous** → continue to CP3

`cp2/cp2.json` (`m81_tti_shield.py recompute` reproduces it from the committed per-episode files). 144 episodes
(Stage 3 Easy 10k on 115000–115015 × 3 E28r children × {NONE, SHIELD(h* = 30)}; Stage 1 Normal 20k report on
115100–115107), all rc 0, local Intel cores, `torch_ppo.evaluate` harness exactly as preregistered.

| child | NONE mean alive | SHIELD mean alive | ratio |
|---|---|---|---|
| 48500 | 6,695.44 | 9,531.88 | 1.424 |
| 48600 | 7,285.56 | 9,490.56 | 1.303 |
| 48700 | 6,170.19 | 9,614.94 | 1.558 |
| **arm** | **6,717.06** | **9,545.79** | **1.421** (≥ 1.08 needed) |

Conditions: arm ratio 1.421 ≥ 1.08 (and > 1.08 × 1.02); 3/3 children improve (≥ 2, and ≥ 3 for "unambiguous");
no child < 0.97 (lowest 1.303); Bombs 0 → **PASS, unambiguous**.
**Stage 1 Normal (report only, 115100–115107):** clears NONE 12/24 → SHIELD **24/24**; deaths 49 → 7; Bombs 0.
**Mechanism (report only, `mechanism_run2`):** Stage 3 fatal transitions 143 → 96 over 1.42× more alive decisions;
override rate 2.5–2.7 % of alive decisions (3,647–4,160 per child); 5.5–10.5 % of overrides are followed by a fatal
transition within 60 decisions (204 / 305 / 436); freeze / jitter: action-change rate 0.19 / 0.21 / 0.18 (NONE) → 0.21 /
0.22 / 0.23 (SHIELD), stay share 0.78 / 0.75 / 0.78 → 0.75 / 0.72 / 0.71 (mild, no freeze). Fatal classes: the
"bullet + laser" (both) class rises (10 → 37) while bullet-only falls (110 → 50): the remaining Stage 3 deaths shift
toward laser-involved situations (TSKILL3 v1 lasers are static). Decisions CP2 **1,318,610** (≤ 2.0M);
M81 total 0.20M + 1.32M = **1.52M** of 5M.

## CP3 result (run 2) — dev eval **SUPPORTED** (final verdict) → auditor before it counts

`cp3/cp3.json` (`m81_tti_shield.py cp3-collect` from the committed runner outputs
`research/rsi/fanout/results/m81-cp3-20261209/` (3 manifests checked); `recompute` reproduces it). 144 SHIELD(h* = 30)
episodes on dev seeds 42152–42167, one E28r child per GitHub-hosted runner (fan-out run 48321468060; all three jobs on
Intel Xeon 6975P-C, pinned math env; same `episode` code as CP2; all rc 0). Decisions **1,614,318** (S3 459,660 + Easy
580,788 + Normal 573,870) ≤ 2.6M.

| condition | value | threshold | |
|---|---|---|---|
| Stage 3 Easy SHIELD arm mean, dev 42152–42167 | **9,501.25** (48500 9,860.6 / 48600 9,388.2 / 48700 9,254.9) = 1.407 × M63 S16 6,754.979 | ≥ 7,295.377 | PASS |
| supervisor split: S3 arm mean on untouched 42160–42167 | **9,438.67** = 1.356 × M63 E28r 6,959.667 on the same seeds | ≥ 6,959.667 | PASS |
| Stage 1 Easy 20k guard | **48/48 clears, 4 deaths** | ≥ 47/48, ≤ 24 | PASS |
| Bombs | 0 | 0 | PASS |
| FALSIFIED checks | CP2 1.421 ≥ 1.00; CP3 9,501.25 ≥ 6,754.979 | — | not falsified |

**Verdict: SUPPORTED** (H81: the obs-only TSKILL3 v1 shield cuts Stage 3 hits without hurting Stage 1). Per the
preregistration this is a **student + obs-only shield** result, reported separately from learned-only numbers, and it
needs the auditor before it counts. Stage 1 Normal 20k (report only): **48/48 clears, ΣD 15** (reference 29/48, ΣD 94).
**Disclosure (unchanged):** h* = 30 was chosen on CP1 states from dev seeds 42152–42159; on the untouched half
42160–42167 the arm mean is 9,438.67 (vs 9,563.8 on 42152–42159), so the selection effect is small.
**Mechanism (report only, `cp3.json` → mechanism):** Stage 3 fatal transitions 28 / 37 / 27 per child (M63's committed
E28r dev episodes died far more often: its per-seed alive values average 6,755); overrides 3,834–4,301 per child
(≈ 2.5 % of alive decisions), 4.6–8.8 % followed by a fatal transition within 60 decisions; Stage 3 action-change rate
0.20–0.23, stay share 0.72–0.76 (no freeze); remaining Stage 3 deaths are bullet-only 51 / bullet+laser 28 / laser 3 /
neither 10. Stage 1 Easy: 4 fatal transitions in 48 episodes; Stage 1 Normal: 15.
**M81 totals:** decisions 0.20M (run 1) + 1.32M (CP2) + 1.61M (CP3) = **3.14M** of 5M; worker runs 2 of ≤ 2.
**Next (brief):** auditor (student + shield result; the shield module is new test-time code) → distil the shield into
the policy; M83 (learned predictor) continues in lane B.
