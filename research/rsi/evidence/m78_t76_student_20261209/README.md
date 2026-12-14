# M78 (G6 LONG, lane B) — distil T76 into the anchored student: CP0 smoke PASS, **CP1 budget infeasible → not preregistered, blocked for re-plan**

Brief: `claude/taisei-rsi-worker-brief-20261209-b.md` task M78 (rank 3, lane B queued after M77; taken in the lane-B
session after M77 stopped at CP1, G7 2a). Driver `research/rsi/m78_t76_student.py` (thin wrapper around the pinned,
unchanged `m76_safe_pickup_teacher.py` e724bbc4… → m74 / m73 / m72 / m70 / m67 / m61); tests
`research/rsi/test_m78_t76_student.py`. **No preregistration was written, no criteria were used, no training seed
was played.**

## CP0 (pre-prereg) — what was done

- **Labelling code:** T76 aux labels computed online in the M72 CONTROL-recipe phase process (`m61.teacher_label`
  replaced through M73's committed phase child): unmasked a_B = T_B, a_3 = v3-m3; a_B = a_3 → a_3 (no fork); else one
  `oracle_lookahead.fork_lookahead` child (unchanged, alive_drop) plays a_B then T_B for 60 decisions from the live
  state. Labels enter the aux buffer exactly when the recipe's own labels do (the M61 recipe adds a phase's states to
  the FIFO only at the next phase, plus phase 0's critic warm-up), so no extra lag. A fresh-process replay check of
  the labelled states is coded (`cp2-fresh`, not run).
- **Rebuild** of parent 48500's M54 aux aggregate (6 × 25,000 decisions, 0 digest mismatches) — reusable by CP1.
- **2-chunk smoke twice identical** (`checks/smoke.json`): parent 48500, one Stage 1 Easy phase of 2 × 512 decisions
  (no warm-up), game seeds from lane B's check block 113000+, single-threaded phase process (shim; the fork's
  single-thread check passed inside the torch process). Runs A and B: step logs (incl. T76 / v3-m3 labels), fork
  logs, train logs and the final model sha256 **identical**; label = v3-m3 on every non-forked decision; stage /
  difficulty 1 on every step.
- Infrastructure note (disclosed): the first smoke attempt failed before any decision — `torch_ppo.train` accepts a
  smoke `game_seed_base` only inside 47000–47999 unless an explicit block is passed; the smoke wrapper now passes
  lane B's block explicitly (same seed sequence). 2 × 1,024 decisions were charged for it although none ran.

## Why CP1 was not started

**Measured on the student's own states (smoke):** T_B ≠ v3-m3 on **676 / 1,024 = 66.0 %** of decisions (gate true on
85 %), **59.9 lookahead decisions per fork**, vetoes 3 (0.44 %). Reference: on full v3-m3 episodes (M76 CP1) the
T_B / v3-m3 disagreement was 36.2 % (54,416 / 150,272).

**CP1 projection** (3 ARM chains × phases 0–5 = 526,848 training decisions, every lookahead decision charged):

| fork share | training + lookahead | + rebuild (300k left) + val (≤ 240k) | brief CP1 line | brief M78 total |
|---|---|---|---|---|
| 66.0 % (smoke, early Stage 1) | 21.35M | ≈ 21.9M | 7.5M | 10M |
| 36.2 % (v3-m3 full episodes) | 11.95M | ≈ 12.5M | 7.5M | 10M |

Either way CP1 exceeds its line by 65–190 % and the whole task budget, so per G6 / G7 (exceed only with a written
reason in the preregistration; > 20 % overrun is a stop condition) this is a supervisor decision, not a worker one.
Wall time: 10.3 decisions/s per phase process at the smoke's fork share → ≈ 14 CPU-hours for the 18 phase processes
(> 7 h on 2 cores, over the 6 h job cap) — about half at 36 %.

**Options for the re-plan (untested):** (1) raise M78's budget to ≈ 13–23M (above the 20M per-candidate soft limit
in the worst case) and fan the 3 chains out to GitHub-hosted runners (one chain per runner, ≤ 6 h); (2) a shorter
veto horizon (e.g. 30 decisions halves the lookahead; changes T76 → needs a teacher re-check); (3) fork only a
deterministic subsample of disagreement states and label the rest a_3 (changes the label source); (4) T76 labels for
the critic warm-up / first phases only.

**Decisions:** rebuild 150,000 + smoke 2 × 41,503 (1,024 + 40,479 lookahead) + 2,048 charged for the failed first
attempt = **235,054**. Evidence: `checks/smoke.json`, `checks/budget.json`, `checks/smoke_A|B/` (step / label / fork /
train / gate / pickup logs).
