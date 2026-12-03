# M63 / E28r — replication of the M61 recipe with fresh training seeds (preregistered Stage 1 deaths criterion)

Brief: `claude/taisei-rsi-worker-brief-20261203-b.md`, task M63 (rank 1), dispatched by the supervisor (Cycle 24).
Driver: `research/rsi/m63_e28r_replicate.py`, a thin wrapper around the **unchanged** M61 driver
`research/rsi/m61_stage3_ppo.py`; tests: `research/rsi/test_m63_e28r_replicate.py` (CI registered in both test steps).
Worker A.

## Preregistration (ledger event cited in `result.json` → `preregistration`)

**H63 (brief verbatim):** the M61 recipe, rerun from the same three M54 E24 parents with new training game seeds and
a new torch seed, reduces Stage 1 Easy deaths well below the parents' (ΣD 40) without losing clears.

**Why it could work / how it can fail (brief):** the PPO surrogate optimises the survival return (death −300, γ 0.999)
on Stage 1 rollouts half of the time and the aux CE anchors to v3-m3 there; M61's Stage 1 deaths fell on 2/3 parents
(20 → 10, 13 → 7; 7 → 7). If M61's gain came from lucky training seeds, a fresh seed draw will not repeat it.

### Design: identical to M61 except the seeds — what changed, as a diff

`git diff f0762084 -- research/rsi/m61_stage3_ppo.py` is **empty**: the M61 driver file is byte-identical
(sha256 `2cadecde…fc36f9`, pinned in the wrapper and checked at start-up of every process; the wrapper refuses to
run otherwise). Every training, evaluation, labelling, aux-buffer, card and aggregation function that runs is M61's
own. The wrapper (`m63_e28r_replicate.py`) changes only these module globals / hooks:

| What | M61 | M63 |
|---|---|---|
| training-seed blocks `BLOCK` (width 1,000, both stages in order) | 76700+ / 77800+ / 78900+ | **80000+ / 81100+ / 82200+** (48500 / 48600 / 48700) |
| forbidden list `FORBIDDEN_RANGES` (fail closed) | dev, sealed, 47000–47999, 50500–58799, 60500–69699, 70500–76599 | same **+ 76700–79899** (all M61 blocks) |
| torch / numpy / python RNG seed of training process j of parent p | 100·p + j | **100·p + j + 1,000,000** (wrapper around `torch_ppo.train`, `seed` keyword only; actual seed logged to `<candidate>/torch_seeds.jsonl`; `phases.jsonl` keeps M61's field `torch_seed` = 100·p + j) |
| aux-minibatch RNG | `default_rng([p, j])` | unchanged |
| names | M61 / E28 / `e28_s3ppo_of_<p>` / T-…-191 | M63 / E28r / `e28r_s3ppo_of_<p>` / this preregistration |
| hard stops | 1.6M per candidate / 5.0M total | **1.3M / 4.0M** (brief) |
| child entry point `ME` | m61 file | the wrapper, which re-applies the rows above, then calls M61's child function |
| orchestration of one candidate (`_chain`) | train → LC S3 → primary eval → mechanism + mask-off → cards | same **minus the mechanism replay, plus a Stage 1 learning curve** (diff below) |
| verdict | H61 (Stage 3) | **H63 (Stage 1 deaths)**, on top of M61's `aggregate()`; M61's H61 criteria are reported as "report only" |

`chain()` vs M61 `_chain()` (unified diff, `checks/chain_vs_m61.diff`): the only behavioural changes are (i) the four
learning-curve episodes on 42152–42155 after phase index 5 now run on Stage 3 **and Stage 1** (20k) and (ii) no
mechanism-replay job; the rest is `m61.`-qualified names.

**Recipe (M61's, unchanged):** parents `evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/model.pt`
(sha256 checked against M54's SHA256SUMS); TSKILL3 v1, reward v2.1, γ 0.999, GAE 0.95, entropy 0.01, lr 1e-4, rollout
512, **fresh Adam** in the first process (`init_optimizer=False`, as M61 wrote in its preregistration), Adam restored
across later processes; critic warm-up 25,088 (Stage 3), then 12 × 25,088 PPO decisions alternating S3, S1, …
(training caps 10k / 20k); aux CE λ 1 toward v3.1 (= v3-m3 on Stage 1), aux buffer 200k FIFO initialised with the
parent's M54 aggregate rebuilt by replay; wall mask on; skills NONE; one native Taisei init per process.

**Primary evaluation (M61's episode child, unchanged):** Stage 1 Easy, 16 dev seeds 42152–42167, 20k cap, wall mask
on, deterministic: clears C and deaths D per candidate. Also Stage 3 Easy, 16 dev seeds, 10k: S8 / S16 (report only).

### Criteria (brief verbatim; decided now)

Parents (M54 `result.json`): C 16 / 13 / 14 = 43, D 7 / 20 / 13 = 40.

- **H63 SUPPORTED:** all of
  - ΣD over the three children ≤ **30** (≤ 0.75 × 40);
  - D(child) < D(parent) on ≥ 2/3 candidates;
  - C(child) ≥ C(parent) − 1 on every candidate (≥ 15 / 12 / 13);
  - Bombs 0 and fatal outward-wall 0 in the primary evaluations (counted over every evaluation episode of both
    stages, as M61's guard counts them: the stricter reading).
- **H63 FALSIFIED:** ΣD ≥ **36** (≥ 0.9 × 40), or ΣC < **41**.
- Otherwise **INDETERMINATE**. Any incomplete candidate → INDETERMINATE.
- **Overlap rule (written now):** both conditions can hold only when ΣC = 40 (every candidate exactly at parent − 1)
  with ΣD ≤ 30; then **FALSIFIED** wins (a falsifier holds).
- **Declared by the brief before the result:** if H63 is SUPPORTED and the auditor finds nothing BLOCKING, the
  supervisor counts it as a verified Stage 1 improvement ("anchored PPO S3/S1" becomes the best verified Stage 1 line
  on deaths). Not a G2 milestone (arm-level result).

### Report only (decided now)

Pooled with M61 (6 children vs 6 parent copies; ΣD, ΣC; post hoc); Stage 3 S8 / S16 vs parents and vs M61 and M61's
H61 criteria applied to the replication (a second look at H61, not a test); per-candidate D vs E25 (38 total) and
M60 ORACLE (31), "not matched"; learning curve after phase index 5 on 42152–42155: Stage 3 S (M61 path) and **Stage 1
deaths / clears** (20k); grad-norm telemetry and the global clip factor (M61's `training` block); mask-off Stage 1
outward rate (42152–42159, 10k); gate v2 (E2 shadow) + stay / jitter (M61 aggregate); DATASET_CARD per candidate
(oracle-fatal sample n = 100 = 50 Stage 3 + 50 Stage 1, seed 6161); F2.

**Cut before the preregistration:** the **mechanism replay** (first in the brief's cut order). Reason: budget, not
wall time — M61 spent 3.90M of which the mechanism replay was 0.40M (incl. a crash); the brief's hard stop here is
4.0M and the projected total without it is ≈ 3.6M. Nothing else is cut (the wall projection is 2.40 h ≤ 3.5 h).

### Budget

≤ 1,300,000 decisions per candidate (training 326,144 + primary eval ≤ 480,480 + report only); hard stop
**4,000,000 total including the checks** (checks + probe 525,453); a job starts only if spent + its worst case fits
both (M61's Budget class). Every process ≤ 2 h. Whole native run ≤ 3.5 h; report-only jobs do not start after 3.0 h
of run wall time (M61's rule).

### Next step by verdict (brief, fixed)

SUPPORTED → the supervisor verifies it and dispatches the auditor (G5 a); then G1 resets; next candidates (the recipe
on the E25 line, a single-agent pick for a later G2 check) in a new brief. FALSIFIED → M61's Stage 1 gain was seed
luck; record it and stop Stage 1 PPO work. INDETERMINATE → report; the supervisor decides.

## Pipeline checks (before the preregistration) — `checks/`

All PASS (`checks/checks.json`, `checks/rate.json`): **525,453 decisions** (checks 515,213 + throughput probe 10,240).

- **(a) Eval-path identity, 6/6:** each parent through the (M61) episode child on 42152, Stage 3 10k and Stage 1 20k,
  is row-identical to its committed M54 episode (trace, report, observer), **and** row-identical to M61's committed
  check rows (`evidence/m61_stage3_ppo_20261203/checks/evalpath_*`: trace, report, observer, lasers).
- **(b) Aux-buffer rebuild, full (not a 10k sample):** 150,000 / 150,000 states per parent, **0 digest mismatches and
  0 v3.1 label mismatches** (450,000 states; the brief's bar is ≤ 0.1%). The rebuilt buffers are the ones the run uses.
- **(c) Smoke, 2,048 decisions per stage (Stage 3: 1,024 warm-up + 1,024 PPO from 48500 with a fresh Adam; Stage 1:
  2,048 PPO continuing, Adam restored), seeds 47900+, M63 torch seed (5,850,000 / 5,850,001), run twice:** identical
  step logs, train logs and final model.
- **(c′) Code path = M61's:** the same smoke with **M61's torch seed** (wrapper offset 0: 4,850,000 / 4,850,001)
  reproduces M61's committed smoke (`m61…/checks/smoke_A`) exactly: step logs, train logs (every loss / grad-norm /
  clip-factor row), label files, aux-norm telemetry and phase records (except wall time). The phase-1 `init_sha256`
  (this smoke's phase-0 checkpoint) differs in raw bytes only because torch_ppo checkpoints embed `asdict(EnvConfig)`
  including `library_path` / `resource_path`, and M61 ran from `/home/claude/rsi/`; re-saving this checkpoint with
  only those two strings changed reproduces M61's sha256 (`fdc17fab…`) **byte for byte**.
- **(c″) The new seed acts:** the M63-seed smoke's sampled moves first differ from M61's at decision 39 (Stage 3) and
  351 (Stage 1).
- **Seed audit:** blocks 80000–80999, 81100–82099, 82200–83199 are pairwise disjoint and disjoint from dev, sealed
  and every block used so far (brief list + 76700–79899); no integer in a seed-named list of any committed evidence
  JSON lies in 79900–83500 (scan of 3,721 JSON files) and no ledger event names one.
- **(d) Wall projection: 2.40 h ≤ 3.5 h** (`checks/rate.json` → `projection`): M61's committed per-job wall times
  (training, primary evals, LC, mask-off, cards; mechanism dropped; Stage 1 LC added at M61's mean Stage 1 episode
  time) scaled by this machine's probe speed vs M61's probe (scale 0.95: 101.2 / 205.6 decisions/s here vs 92.75 /
  195.4 in M61); CPU 17,292 s over 2 slots; training chain 5,766 s.

Environment: library `ada4c173…` (build_rebuilt_sim.sh + shared SDL3 3.4.12; validate_rebuilt_sim PASS),
nothreads shim `a8e7beee…`, torch 2.9.1+cu128 CPU, Python 3.13.
