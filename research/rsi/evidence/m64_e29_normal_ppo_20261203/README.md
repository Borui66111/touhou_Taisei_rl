# M64 / E29 — anchored PPO on Stage 1 Normal from the three verified E28r children

Brief: `claude/taisei-rsi-worker-brief-20261203-c.md`, task M64 (rank 1), dispatched by the supervisor (Cycle 27).
Driver: `research/rsi/m64_e29_normal_ppo.py`, a thin wrapper around the **unchanged** M61 driver
`research/rsi/m61_stage3_ppo.py` (as M63's); tests: `research/rsi/test_m64_e29_normal_ppo.py` (CI registered in both
test steps). Worker A.

## Preregistration (ledger event cited in `result.json` → `preregistration`)

**H64 (brief verbatim):** the M61/M63 anchored-PPO recipe with rollouts alternating Stage 1 **Normal** / Stage 1 Easy
raises the E28r children's Normal survival by ≥ 15% without losing Easy.

**Mechanism (brief):** PPO optimises the survival return directly (death −300, γ 0.999); on Easy it took the students
past the teacher's death rate. Normal deaths are dodging errors at a few predictable moments (M62), which on-policy
return optimisation can fix where imitation of v3-m3 (2/16 on Normal) cannot.

### Design: single factor vs M63 = the rollout difficulty of the "S3" phases

`git diff 86f93db7 -- research/rsi/m61_stage3_ppo.py` is **empty**: the M61 driver file is byte-identical (sha256
`2cadecde…fc36f9`, pinned in the wrapper and checked at start-up of every process). Training (`m61.cmd_phase`), aux
labelling, the aux buffer and its rebuild (`m61.cmd_rebuild`), the slot pool and the budget ledger are M61's own
functions. The wrapper changes only:

| What | M63 | M64 |
|---|---|---|
| parents | M54 E24 children | **M63 E28r children** `evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt` (sha256 vs M63's SHA256SUMS; `m61.parent_model` / `parent_sha`) |
| phase stage / difficulty (`m61.STAGE_OF_PHASE`, `m61._cfg`) | S3, S1, S3, … (Easy; `_cfg` hard-codes `difficulty=1`, m61 line 287) | **all Stage 1**; phase index even = **Normal (2)**, odd = Easy (1); `_cfg` replaced in the wrapper by the same EnvConfig with the phase's difficulty passed explicitly |
| critic warm-up (25,088, shares process 0) | Stage 3 Easy | **Stage 1 Normal** |
| difficulty check | — | M56 method in every training process: `State.difficulty` (pre-step snapshot) at every reset and every pre-step state == the phase's difficulty, else fail closed; logged per phase in `<candidate>/difficulty/phase<j>.json` |
| aux labels | v3.1 (Stage 3) / v3-m3 (Stage 1) | **v3-m3 on both difficulties** (`m61.teacher_label` on Stage 1 = `m58.v3m3`; the planner labels the state it sees) |
| aux buffer | 200k FIFO: lineage M54 aggregate (rebuilt by replay), then each phase's states | unchanged (same rebuild child, same lineage M54 aggregate) |
| training-seed blocks (width 1,000, both difficulties in order) | 80000+ / 81100+ / 82200+ | **86100+ / 87200+ / 93100+** (48500 / 48600 / 48700); forbidden list adds 70500–83199 (every block used so far; the brief says 70500–82299, M63's last block reaches 83199) |
| torch / numpy / python seed of process j of parent p | 100·p + j + 1,000,000 | **100·p + j + 2,000,000** (M63's wrapper around `torch_ppo.train`, seed keyword only; actual seed logged in `torch_seeds.jsonl`) |
| evaluation child | m54 episode child (Easy) | the same `m54.cmd_episode`, with the EnvConfig difficulty 1 → D (M56 method: an EnvConfig factory that fails closed on anything but stage 1 / difficulty 1) and M56's read-only observer (`State.difficulty` at reset and every pre-step state → `<prefix>.difficulty.json`); D = 1 reproduces M63's committed rows (check a) |
| orchestration | M61 `_chain` per candidate | three training chains (priority 0); the parents' Normal evaluation queued behind them (priority 2); each child's primary evaluation as soon as its chain ends (priority 1). An evaluation job reserves budget only once it holds a slot. **Report-only jobs start only after every primary job has finished.** |
| names / budget | M63, E28r, `e28r_s3ppo_of_<p>`; 1.3M / 4.0M | M64, E29, `e29_s1nppo_of_<p>`; 1.3M per candidate / **4.0M total incl. checks** |

**Recipe (as M63):** TSKILL3 v1 (612 inputs), reward v2.1, γ 0.999, GAE 0.95, entropy 0.01, lr 1e-4, rollout 512,
**fresh Adam** in process 0 (`init_optimizer=False`), Adam restored across later processes; critic warm-up 25,088
(Normal), then 12 × 25,088 PPO decisions N, E, N, E, …; aux CE λ 1, aux minibatch 64; 20k training cap; wall mask on in
rollout and update; skills NONE; one native Taisei init per process.

**Primary evaluation (same run, after training; wall mask on, deterministic argmax, skills NONE, 20k cap):**
- Stage 1 **Normal**, 16 dev seeds 42152–42167, for the **3 parents and the 3 children**: C_N (clears), D_N (deaths),
  S_N (clear-as-cap mean: 20,000 if won else alive frames).
- Stage 1 **Easy**, 16 dev seeds, children only (parents = M63's committed numbers 16/16/16, deaths 9/4/6): C_E, D_E.

### Criteria (brief verbatim; decided now)

- **SUPPORTED:** all of
  - arm mean S_N(children) ≥ **1.15 ×** arm mean S_N(parents);
  - S_N(child) > S_N(parent) on ≥ 2/3 candidates;
  - ΣC_N(children) ≥ ΣC_N(parents);
  - Easy guard ΣC_E ≥ **46** and ΣD_E ≤ **30**;
  - Bombs 0 and fatal outward 0 in all primary evaluations (children Normal + Easy and parents Normal).
- **FALSIFIED:** S_N ratio ≤ **1.03**, or ΣC_E < **44**, or ΣD_E > **40**.
- Otherwise **INDETERMINATE**; any incomplete candidate or incomplete parent evaluation → INDETERMINATE.
- SUPPORTED and FALSIFIED cannot both hold (1.15 > 1.03, 46 ≥ 44, 30 ≤ 40).
- **Declared by the brief:** SUPPORTED + no BLOCKING audit → a verified improvement (Stage 1 Normal row: first student
  gain on a new difficulty). A G2 check is decided separately by the supervisor (not pre-promised).
- **Next by verdict (fixed by the brief):** SUPPORTED → supervisor verifies, auditor (G5 a), then a single-agent pick
  for a G2 decision + M65 labels as the next lift. FALSIFIED → no further Normal PPO until M65 gives a better teacher.
  INDETERMINATE → report; the supervisor decides.

### Report only (decided now)

Teacher v3-m3 Normal reference from M56's committed reports (2/16, 46 deaths; S_N recomputed); per-seed first-hit
decision and every hit decision on Normal for parents vs children, with counts of episodes hit inside / run past the
decision windows 3,240–3,260 and 4,580–4,600 (M62's teacher death points); learning curve S_N on 42152–42155 after
phase index 5 (Normal); clip factor and PG / aux pre-clip gradient norms, by difficulty; v3-m3 label agreement of the
(sampled) rollout actions and aux accuracy, by difficulty; DATASET_CARD per candidate (oracle-fatal sample n = 100 = 50
Normal + 50 Easy pre-step-alive vulnerable rollout states, seed 6161, each with its difficulty).
**Cut before this preregistration (budget; the brief's cut order):** mechanism replay, mask-off.

### Budget

≤ 1.3M decisions per candidate (training 326,144 + Normal and Easy evaluation ≤ 640,480 + report-only); hard stop
**4.0M total including the checks**; a job starts only if the budget stays within both stops. Every process ≤ 2 h;
one native init per process; whole native run ≤ 3.5 h (projection below); report-only jobs do not start after 3.0 h of
run wall time. SGT-day 2026-12-03 ≈ 15.28M before this run.

### Checks before this preregistration (`checks/checks.json`, `checks/rate.json`)

All PASS; **510,730 decisions** (incl. the 5,120-decision Normal throughput probe). Library sha256 `8496a037…74a8`
(build_rebuilt_sim.sh + shared SDL3 3.4.12; validate_rebuilt_sim PASS), shim `a8e7beee…`, torch 2.9.1+cu128 CPU,
Python 3.13.

- **(a) eval-path identity.**
  - Easy 42152 for each parent through the M64 episode child (D = 1, M56 observer installed): trace, report, observer
    and laser rows identical to M63's committed `eval_s1/s1_42152` rows for **3/3** parents (12,371 / 12,243 / 11,913
    rows; all won), reported difficulty [1].
  - v3-m3 Normal 42152 through M56's own episode child: trace (9,691 rows), report and M56 observer rows identical to
    M56's committed `eval/v3m3/eval_42152`; `State.difficulty` = 2 on every step (game over after 3 deaths).
  - Parent 48500 Normal 42152 through the M64 child, first 600 decisions, twice: identical trace / observer rows,
    reported difficulty [2] both times; enemy bullets per decision differ from the Easy run (mean 7.56 vs 2.94 over the
    first 600; M56 c4 method).
- **(b) aux-buffer rebuild** (M61's unchanged rebuild child; needed by the run): 150,000 / 150,000 states per lineage,
  0 digest mismatches, 0 label mismatches; per-iteration feature and label sha256 identical to M63's committed checks
  for 3/3 lineages (the code path is byte-identical).
- **(c) smoke, run twice** (parent 48500, seeds 47900+): process 0 = Normal (1,024 critic warm-up + 1,024 PPO, fresh
  Adam), process 1 = Easy (2,048 PPO, Adam restored): identical step logs, train logs and final model; reported
  difficulty [2] on all 2,048 pre-step states of process 0 and [1] on all 2,048 of process 1; torch seeds 6,850,000 /
  6,850,001 (= 100·p + j + 2,000,000); 0 TSKILL3 cache misses; 0 mask-invalid labels; game seeds 47900 / 47901.
- **(d) wall projection** (`checks/rate.json`): Normal PPO 122.5 decisions/s (5,120-decision probe), Easy 238.1
  (smoke process 1); training ≈ 2,138 s per candidate; evaluation episode times from M63's committed Easy eval jobs
  (scaled) and M56's Normal episode lengths (+25% allowance). Whole run **≈ 1.66 h** (primary only ≈ 1.55 h) ≤ 3.5 h.
  Nothing further cut beyond the mechanism replay and mask-off (budget).
- **(e) seed audit:** blocks 86100–87099 / 87200–88199 / 93100–94099 are disjoint from dev, sealed and every forbidden
  range; a scan of every `*.json` / `*.jsonl` file under `research/rsi/evidence/` (4,130 files, 25,245 integers stored
  under seed-named keys, e.g. `game_seeds_used`, `game_seeds`, `train`) finds **0** seeds inside them.
- M61 driver sha256 = the pinned `2cadecde…fc36f9`; `git diff 86f93db7 -- research/rsi/m61_stage3_ppo.py` is empty.

**Budget plan:** checks 0.51M + training 3 × 326,144 ≈ 0.98M + primary evaluation (children Normal + Easy, parents
Normal; expected ≈ 1.5M, worst 2.88M) + report-only (learning curve, cards; skipped at the hard stop) ≤ 4.0M.

## Result — **H64 FALSIFIED** (S_N ratio 0.931 ≤ 1.03)

`result.json` → `verdict_h64`; `m64_e29_normal_ppo.py recompute <this dir>` → result and cards reproduced, 0 manifest
mismatches. Run 15:35–17:30 SGT (2 cores), including one infrastructure interruption (below).

**Primary evaluation** (16 dev seeds each, 20k cap, wall mask on, deterministic, skills NONE; reported difficulty
checked on every step of every episode):

| Lineage | Parent Normal C_N / D_N / S_N | Child Normal C_N / D_N / S_N | Child Easy C_E / D_E (parent M63) |
|---|---|---|---|
| 48500 | 12 / 29 / 17,089.3 | **4 / 42 / 10,844.3** | 16 / 2 (16 / 9) |
| 48600 | 7 / 36 / 12,676.9 | **10 / 33 / 15,491.6** | 16 / 4 (16 / 4) |
| 48700 | 10 / 29 / 15,697.2 | **11 / 28 / 15,990.4** | 14 / 13 (16 / 6) |
| Σ / arm mean | 29 / 94 / 15,154.5 | 25 / 103 / 14,108.7 | 46 / 19 (48 / 19) |

- Arm mean S_N children / parents = 14,108.7 / 15,154.5 = **0.931** (≤ 1.03 → FALSIFIED); child > parent on 2/3
  (48600 +22%, 48700 +1.9%, 48500 −36.5%); ΣC_N 25 < 29. Easy guard holds (ΣC_E 46 ≥ 46, ΣD_E 19 ≤ 30). Bombs 0,
  fatal outward 0 in all 144 primary episodes.

**Report only.**
- **The parents were already far above the teacher on Normal:** E28r parents 29/48 clears, S_N 15,154 vs v3-m3 2/16,
  46 deaths, S_N 9,521.75 (M56, recomputed from its committed reports). The Easy-trained anchored-PPO students
  transfer zero-shot to Normal much better than the M56 students (E23/E22c ≤ 4/16).
- **Death points:** no parent episode is hit inside the teacher's windows 3,240–3,260 or 4,580–4,600; children hit the
  3,250 window in 2 / 0 / 5 of 16 episodes (48500 / 48600 / 48700) and never the 4,590 window. Parents' and children's
  first hits cluster at ≈ 3,470–3,560 and ≈ 1,100–2,000 instead.
- **Learning curve** (4 seeds 42152–42155, after phase index 5 = 3 Normal + 3 Easy phases): S_N 17,335.8 / 16,716.8 /
  20,000 vs final 11,546.8 / 16,928.0 / 20,000 and parents 17,323.3 / 9,625.3 / 16,789.0 — 48500 was at parent level
  mid-run and fell by the end (the M61 Stage 3 pattern); 4 seeds only.
- **Training telemetry** (by difficulty): mean global clip factor 0.10–0.11 on both difficulties (binds on nearly every
  minibatch, as M61/M63); PG-surrogate vs aux-CE pre-clip grad norm ≈ 2.4–2.7 vs 3.4–3.7; aux accuracy 0.69–0.70
  (Normal) / 0.68–0.69 (Easy); sampled rollout actions equal the v3-m3 label on 48–49% of Normal and 57–59% of Easy
  states; training-rollout deaths on Normal 22 / 46 / 17 (in 20 / 22 / 18 episodes).
- **DATASET_CARDs** (`e29_s1nppo_of_<p>/DATASET_CARD.json`): oracle-fatal v3-m3 labels Normal 2/49, 1/49, 1/50, Easy
  0/48, 0/43, 2/49. For 48600, 3 card label jobs (6 Easy states) were skipped at the 4.0M hard stop (sample 93 of 100;
  report only, disclosed in `skipped_jobs`).

**Infrastructure failure (disclosed; primary evaluation unaffected):** the session container restarted ≈ 16:51 SGT
during the primary evaluation (all training finished; 48700 Normal 8/16 and Easy 0/16 and the parents' Normal 0/48
pending). A `resume` mode was added to the wrapper after the preregistration (orchestration only, like M61's
`resume-report`): it charged the in-flight reservations as used (40,030), removed the two killed episodes' partial
files (stderr only), ran every missing primary episode through the unchanged `_eval_job` / episode child (deterministic
evaluation), then the report-only jobs under the original rules, then finalize. Training, evaluation and verdict code
are unchanged since the preregistration commit.

**Decisions: 3,990,626** (checks 510,730 + run 3,479,896: children 979,395 / 949,041 / 1,043,555 ≤ 1.3M each, parents'
Normal 178,687 / 153,189 / 176,029; hard stop 4.0M). Every process < 2 h; one native init per process.

**Next by the brief's fixed FALSIFIED branch:** no further Normal PPO until M65 gives a better teacher. Not a verified
improvement (G1 clock unchanged).
