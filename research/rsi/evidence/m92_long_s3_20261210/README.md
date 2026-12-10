# M92 — shielded Stage 3 training past 10k (G6 LONG, lane B)

Brief `claude/taisei-rsi-worker-brief-20261210-d.md`, task M92 (rank 3, lane B). Dispatched by the supervisor (Cycle 58,
2026-12-10 11:3x SGT). Driver `research/rsi/m92_long_s3.py`, tests `research/rsi/test_m92_long_s3.py`.

## Preregistration (written before any M92 training phase, validation or dev episode)

**H92 (brief, verbatim):** with shielded rollouts (M87 ARM recipe) most Stage 3 segments now reach 10k, so raising the
Stage 3 training cap from 10k to 20k exposes the policy to late-stage / boss states it never trained on and improves
**learned-only** Stage 3 Easy 20k survival (and gives the first learned-only Stage 3 clears).

**Design.**
- **Driver:** thin wrapper over `m90_scale_distill.py` (sha256 `9ec04264…` pinned; M90's pin of `m87_shield_distill.py`
  `285a086b…` and M87's pins of `m75_scale_ppo.py` `934813a3…` / `tti_shield.py` `1ceaa6d4…` stay in force). M90's and
  M87's module constants are rebound; every M90 / M87 / M75 function runs unchanged.
- **PARENT** per lineage (48500 / 48600 / 48700) = M87 ARM's committed index-71 chain state
  (`fanout/results/m87-cp1b-20261210/cp1-<p>/m87_shield_of_<p>/cp1_model_phase71.pt`, model + Adam; read only,
  sha256-gated by `m90.index71`: file = committed state = runner manifest).
- **FIFO window at index 72** restored exactly as M90 (`m90.prepare` unchanged: `phase<i>.Y.npy` sizes of indices 0–63
  from the committed labels; X / M / Y of indices 64–71 by digest-checked replay of M87 ARM's committed steps logs, at
  the 10k Stage 3 cap those logs were recorded with; M54 dropped).
- **ARM:** indices **72–89** (18 phases) per lineage = the M90 phase process (`m87.cmd_phase --arm shield`: every rollout
  movement action through `tti_shield.shield_action` h* = 30 on the policy's own forward input; on an override the
  shield action is executed, stored with its log-probability under the policy and used as the aux label; all other
  labels v3.1 (Stage 3) / v3-m3 (Stage 1); lr 1e-4 with the saved Adam restored; γ .999, GAE .95, entropy .01, aux CE
  λ 1, FIFO 200k, wall mask on, skills NONE; Stage 3 Easy on even and Stage 1 Normal on odd indices; torch seed
  100 p + j + 8,700,000) with **one recipe change: `m61.TRAIN_CAP[3]` = 20,000** (Stage 3 rollout episodes capped at
  20,000 decisions instead of 10,000; Stage 1 stays at 20,000; decisions per phase unchanged, 25,088). Every phase
  process records the EnvConfig `torch_ppo.train` receives (`m92_cfg/phase<j>.json`) and fails closed unless a
  Stage 3 phase runs at 20,000 and a Stage 1 phase at 20,000.
- **Rollout seeds (ARM):** lane-B blocks **122000–122299 (48500), 122300–122599 (48600), 122600–122899 (48700)**, episode
  counter restarted at 0 (index-71 state rewritten with `next_episode_index` 0); torch_ppo's request check gets the
  block widened to 1,000 seeds exactly as M87/M90 (`widen_request_block`; played seeds stay in the 300-seed block,
  enforced by m61's SpyEnv). The validation range 122900–122999 is added to m61's forbidden ranges.
- **CONTROL** = M90's committed `cp1_model_phase89.pt` per lineage (`fanout/results/m90-train-20261210/train-<p>/
  m90_arm_of_<p>/`; same parent, recipe and indices at the 10k Stage 3 cap; sha256-gated: file = `cp1_state_phase89.json`
  = runner manifest; not retrained). As briefed, CONTROL's rollouts used M90's seed blocks 121000–121899, so ARM and
  CONTROL differ in the Stage 3 cap **and** the rollout seeds (the brief's matched CONTROL is the committed M90 chain).
- **Execution:** GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded per job), spec `m92-cp1-20261210`,
  **one job per lineage**: window replay → CONTROL and PARENT validation episodes on spare cores while the chain trains
  72 → 89 → ARM-89 committed (`cp1_model_phase89.pt` + state) → ARM-89 validation. Outputs committed back and collected
  with manifests (`m92_long_s3.py cp1-compute`). A job that hits its wall limit (4.9 h) commits the last completed index
  as `resume_model_phase<j>.pt`.

**Seeds.** Block 122000–122999 scanned before this preregistration (`checks/checks.json` → `seed_scan`): 0 played
overlaps in 10,605 evidence + 5,436 fan-out result files (M75's seed-keyed scanner), 0 ledger metric hits, 0 ledger text
hits. Rollouts 122000–122899 (above). **Validation (CP1; each seed played by all 3 lineages, policy only, every cap
20,000):** Stage 3 Easy **122900–122907**, Stage 1 Normal **122920–122923**, Stage 1 Easy guard **122940–122943**.
Dev 42152–42167 only in CP2. Never 104000–109999 / 130000–139999 (lane A); sealed 43000–43099 never. Local checks used
the M61 smoke block (47xxx) and two of M90's committed V seeds (119400 / 119200, identity only).

**Episode child (CP1 and CP2):** M87 CP2's dev child unchanged (`m87.cmd_dev_episode` = M75's validation child: m54
episode child, deterministic argmax, mask on, skills NONE, M56 difficulty observer, every cap 20,000), gates rebound:
CP1 = ARM-89 (job-local file = its state), CONTROL, PARENT on the val seeds above; CP2 = ARM-89 (committed: file = state
= runner manifest) on 42152–42167, refused unless the ledger holds this preregistration and an M92 CP1 measurement
event with status succeeded and `cp1_unambiguous` true. COMBO (report only) = M85's harness (`m85.cmd_episode`
unchanged: torch_ppo.evaluate + `m81.ShieldGuard` h* = 30) with the model gate rebound to the committed ARM-89 model and
the seed gate to the dev seeds (same CP1 gate).

### Checkpoints and criteria (brief verbatim; readings fixed here before any data)

| CP | Content | Pass (all) | Expected decisions / wall |
|---|---|---|---|
| 1 | index 89 val, policy only, 20k cap: ARM, CONTROL, PARENT on the same seeds | ARM S3 val 20k arm mean ≥ **1.05 ×** CONTROL's AND ≥ 1.00 × PARENT's; ARM Normal clears ≥ CONTROL's − 1; Easy ≥ 10/12; Bombs 0 | window 0.60M + training 1.35M + val (144 episodes) ≈ 1.9M ≈ 3.9M; ≈ 2–2.5 h per runner job |
| 2 | ARM index 89, dev 42152–42167, policy only: S3 Easy 20k, Normal 20k, Easy 20k | **SUPPORTED** iff ARM S3 dev 20k arm mean ≥ **1.05 × 8,861.31 = 9,304.38** (M87 ARM-71 dev) AND Normal ≥ 42/48 AND Easy ≥ 46/48 with ≤ 24 deaths AND Bombs 0. **FALSIFIED:** CP1 FAIL or S3 dev < 1.00 × 8,861.31. Else INDETERMINATE | dev ≈ 1.5M + COMBO report ≈ 0.6M; ≈ 1 h on 3 runners |

Readings:
- **Stage 3 20k value** = 20,000 if cleared, else alive frames (QA-15; `m92.value20` = M87 CP2's `value20`). **S3 val
  20k arm mean** = mean of the 3 lineage means (8 val seeds each) — for ARM, CONTROL and PARENT alike.
- **Normal clears** pooled over the 3 lineages (12 episodes per model); "ARM Normal clears ≥ CONTROL's − 1" compares
  the pooled counts. **Easy ≥ 10/12** = ARM's 12 Easy-guard episodes. **Bombs 0** = all 48 ARM val episodes (CONTROL /
  PARENT bombs reported).
- **Unambiguous CP1 pass** (self-continue to CP2 in this session): > 2 % relative margin on both ratio conditions
  (ARM > 1.02 × 1.05 × CONTROL and > 1.02 × PARENT), ≥ 1 count over each count condition (ARM Normal ≥ CONTROL's;
  Easy ≥ 11/12), Bombs 0. Otherwise stop and wake the supervisor.
- **CP2 reference** 8,861.31 = M87 ARM-71 dev S3 20k arm mean exactly 141,781 / 16 = 8,861.3125 (`evidence/
  m87_shield_distill_20261210/cp2/cp2.json`, committed 0cdbcf1a) → threshold 1.05 × = **9,304.378125** (brief: 9,304.38).
  S3 dev arm mean = mean of the 3 lineage means (16 dev seeds each); Normal and Easy clears / deaths pooled over 48
  episodes; Bombs over all 144 ARM dev episodes.
- **10k-truncated rule (exact; report only):** `value10` = 10,000 if the episode lasted ≥ 10,000 decisions
  (`frames ≥ 10,000`, which includes a clear), else `alive_frames` — **identical to `m87.value10`** (audit 17).
- A CP verdict is replaced by INFRA_FAIL (no hypothesis claim) if any episode's reported difficulty differs from its
  block's, any phase's EnvConfig record is not the arm's cap, or the shield consistency check fails.

**Report (no criterion):** learned-only Stage 3 clears per model at val and dev (first ever if > 0); 10k-truncated S3;
share of Stage 3 training segments reaching 10k and 20k and decisions at k ≥ 10,000; override-rate trend over 72–89;
deaths by class (`fatal.json`); **COMBO (ARM-89 + shield h = 30) S3 dev 20k, report only** (vs M85 COMBO 12/48).

**Budget.** M92 ≤ **6.2M** decisions; expected ≈ 6.3M (checks ≈ 0.27M + CP1 ≈ 3.9M + CP2 ≈ 1.5M + COMBO report ≈ 0.6M;
written reason for the ~2 % over the line: the brief's estimate excludes the 0.27M step 0 / checks), **hard stop 7.0M**
(fail closed). CP1: per job hard stop **1,615,000** (window 200,704 + 18 × 25,088 + 48 × 20,015 = 1,613,008) → CP1 line
4.845M worst. CP2: per-job hard stop = ⌊(7.0M − decisions used through CP1) / 3⌋ and ≤ 64 × 20,015; COMBO episodes run
last and are cut first (`--no-combo` if the projected total would pass 7.0M). ≤ 2 worker runs; by 2026-12-14 18:00 SGT;
jobs ≤ 6 h (runner wall limit 4.9 h, timeout 330 min).

**Fallback (brief):** CP1 FAIL → longer training episodes do not help at this budget; Stage 3 learned-only gains need a
better teacher / labels; stop, wake the supervisor.

**Dataset card:** the ARM's training data (rollout states + aux labels of indices 72–89) get `DATASET_CARD.json` at CP1
(sources, label mix incl. shield-override labels, seeds, caps, sizes per phase, known biases).

### Step 0 + checks (before this preregistration; `checks/checks.json`, `checks/identity/identity.json`, all PASS; 248,479 decisions charged to M92)
- Pins: `m90_scale_distill.py` 9ec04264…, `m87_shield_distill.py` 285a086b…, `m75_scale_ppo.py` 934813a3…,
  `tti_shield.py` 1ceaa6d4…. Local library `libtaisei_sim.so` sha256 bc63e608… (build_rebuilt_sim.sh + shared SDL3
  taisei-3.4.12; `checks/validate_rebuilt_sim.json` PASS); torch 2.9.1+cu128 CPU; Python 3.13; local CPU Intel Xeon
  @ 2.10GHz, pinned math env.
- sha256 gates: PARENT (M87 ARM index 71) 4b7aa00d… / 257040a5… / 7cd7c4cc…; CONTROL (M90 index 89) a664da5a… /
  0161ea30… / 7ce78991… (file = state = runner manifest, all 3 lineages).
- Seed audit: blocks 122000–122299 / 122300–122599 / 122600–122899 pairwise disjoint and outside every forbidden range
  (incl. dev, sealed, M87's V 119200–119499 and M92's val range 122900–122999); seed scan of 122000–122999 clean (above).
- Window restore of lineage 48500 (indices 64–71 from M87 ARM's committed steps logs): 8 × 25,088 = 200,704 decisions,
  **0 digest mismatches**.
- **Step 0 (brief, fail closed) — PASS:** one full-length smoke Stage 3 phase (index 72, 25,088 decisions, M61 smoke
  block, seeds 47900 / 47901) of the M92 phase child from the restored state: the EnvConfig record shows
  **max_frames 20,000** (stage 3, difficulty 1); **5,088 decisions with episode step k ≥ 10,000** (4,960 alive; segment
  maxima 14,729 and 10,357 — the second ended at the phase boundary; one episode finished at 14,530 alive frames), so
  the premise holds under the shield; their v3.1 labels are valid actions and equal the labels npz (4,952 of the 4,960
  alive late labels are mask-valid); shield consistency OK (983 overrides, executed = step move, label = shield action
  on overrides; override rate 3.96 % of alive decisions); 25,088 decisions logged. The v3.1 label is a function of the
  current snapshot only (M88 step 0), so it is defined past 10k.
- **Episode-child identity (no new seed):** CONTROL 48500 (M90 index 89) through exactly the M92 `val-episode` rebinding
  on two of M90's committed V episodes (Intel 6975P-C runner): S1 Easy 119400 (20k cap in both) — report and all 12,548
  actions identical; S3 Easy 119200 (V cap 10k, here 20k) — the first 10,000 actions identical (the 20k episode ran to
  10,139). 22,687 decisions.

## CP1 result — PASS, but borderline (not unambiguous) → stopped for supervisor review (no CP2 / dev episode)

Fan-out run **48469726514** (spec `m92-cp1-20261210`, pinned math env, one job per lineage): 48500 AMD EPYC 9V74
1.66 h, 48600 Intel Xeon Platinum 8370C 2.44 h, 48700 AMD EPYC 7763 2.18 h; all three chains complete to index 89
(rc 0; window 64–71 replayed with 0 digest mismatches in each job; shield consistency OK and EnvConfig record = 20,000
(S3) / 20,000 (S1) in 18/18 phases per lineage); outputs committed back by the runners to
`research/rsi/fanout/results/m92-cp1-20261210/cp1-<p>/` (manifests checked by `cp1-compute`). `cp1/cp1.json` =
`m92_long_s3.py cp1-compute`. CONTROL (M90 index 89) and PARENT (M87 ARM index 71) were evaluated in the same job as the
lineage's ARM (same CPU), i.e. 48500's CONTROL (trained on Intel) was evaluated on AMD — reproducibility is per job vendor.

| lineage | S3 val 20k mean (8 seeds) ARM / CONTROL / PARENT | Normal clears ARM / CTRL / PAR (of 4) | Easy ARM (of 4) |
|---|---|---|---|
| 48500 | 7,959.75 / 9,559.875 / 8,491.625 | 4 / 4 / 4 | 4 |
| 48600 | **12,010.125** / 9,500.375 / 8,392.375 | 3 / 4 / 4 | 4 |
| 48700 | 8,948.625 / 8,214.625 / 8,460.25 | 4 / 3 / 4 | 4 |
| **arm mean** | **9,639.5 / 9,091.625 / 8,448.083** | **11 / 11 / 12 (of 12)** | **12/12** |

- ARM ≥ 1.05 × CONTROL: 9,639.5 ≥ 9,546.206 → **pass (ratio 1.0603; margin +0.98 % — unambiguous needs > 2 %, i.e. > 9,737.13)**.
- ARM ≥ 1.00 × PARENT: 9,639.5 ≥ 8,448.08 → pass (1.141; unambiguous).
- ARM Normal clears 11 ≥ CONTROL 11 − 1 = 10 → pass (unambiguous, ≥ 1 count over).
- Easy 12/12 ≥ 10 → pass (unambiguous). Bombs 0 (all 144 val episodes) → pass. Fatal outward 0; difficulty [1] / [2] / [1]
  at every step of every episode.
- **CP1 PASS (preregistered rule), not unambiguous** (S3-vs-CONTROL margin 0.98 % ≤ 2 %) → per the preregistration stop
  and wake the supervisor; CP2 is not started.

**Report (no criterion):**
- Stage 3 val clears **0/24 for every model** (all 72 Stage 3 episodes per model end in game over; deaths 24 / 24 / 24);
  10k-truncated (`value10`) S3 arm mean ARM 8,800.8 / CONTROL 8,975.7 / PARENT 8,336.1 — the ARM's edge over CONTROL is
  entirely past 10k (20k-mean gain +547.9, 10k-truncated −174.9).
- The ARM gain is uneven: 48600 +26.4 % vs CONTROL, 48700 +8.9 %, **48500 −16.7 %**.
- Deaths by class (S3, ARM): bullet-only 57, both 4, laser-proximate 2, neither 9 (CONTROL 59 / 6 / 1 / 6).
- **Training mechanism:** Stage 3 training segments reaching 10k: 10/19, 13/21, 10/23 (33/63 = 52 %, as M90's 52 %);
  reaching the 20k cap: 0 / 0 / 2; Stage 3 training decisions at k ≥ 10,000: **166,704 of 677,376 (24.6 %)** — the
  late-stage states the 10k cap never produced. Shield override rate on S3 phases first → last: 4.13 → 3.44 %,
  2.98 → 3.01 %, 6.07 → 3.24 % of alive decisions.
- `DATASET_CARD.json`: 54 phases, 1,354,752 states (S3 677,376 incl. 166,704 at k ≥ 10,000; S1 677,376), 36,178
  shield-override labels.

**Decisions:** checks 248,479 + CP1 jobs 3,489,871 (window 3 × 200,704 + training 3 × 451,584 + val 144 episodes
1,533,007) = **M92 3,738,350** of 6.2M (hard stop 7.0M); CP1 per-job hard stop 1,615,000 held (max job 1,180,076).
Remaining CP2 projection (if continued): dev ARM ≈ 1.5M + COMBO report ≈ 0.6M → ≈ 5.8M total.

## Amendment B (supervisor Cycle 61, brief 2026-12-10-f rank 3) — written before any CP2 / dev episode

Quoted from the brief: *"Commit a ledger event (kind `experiment_plan`, parent = current last event, citing M92 and
prereg T-20261128-288) quoting this amendment **before any dev episode**; let the CP2 gate accept a CP1 pass plus this
amendment event instead of `cp1_unambiguous` (smallest code change; test it). **CP2 criteria unchanged** (SUPPORTED iff
ARM-89 S3 dev 20k arm mean ≥ 9,304.38 AND Normal ≥ 42/48 AND Easy ≥ 46/48 with ≤ 24 deaths AND Bombs 0; FALSIFIED iff
S3 dev < 8,861.31; else INDETERMINATE). **Added, report-only (no criterion):** CONTROL (M90 index 89) on dev S3 Easy 20k,
3 lineages (48 episodes), so the 20k-cap mechanism can be separated from "more indices" (if ARM ≈ CONTROL on dev, any
gain is credited to continued training, not the cap). COMBO report as preregistered. CP2 + report hard stop 2.6M; M92
total ≤ 7.0M."*

Implementation (orchestration only; every episode child unchanged):
- `cp2_gate(events)` (pure, tested in `test_m92_long_s3.Cp2GateAmendmentB`): the CP2 gate opens on an unambiguous CP1
  event (old rule) **or** on a CP1 event with status succeeded and `cp1_pass` true that is followed in the ledger by an
  `experiment_plan` event whose intervention starts with "M92 Amendment B" and that cites the CP1 event. Every dev
  episode (ARM, CONTROL, COMBO) and the `m92-cp2` runner check it.
- `val-episode --set dev` additionally accepts `--who ctrl` on the S3 Easy block only (model = M90's committed index-89
  model, sha256-gated by `ctrl_model`); files under `m90ctrl_of_<p>/dev_phase89/s3e/`.
- `m92-cp2` queue per lineage job, in priority order: ARM dev 48 (primary: S3 Easy, S1 Normal, S1 Easy × 16 dev seeds)
  → CONTROL S3 dev 16 (report) → COMBO 16 (report, cut first). Per-job hard stop **866,666** (= ⌊2.6M / 3⌋);
  `CP2_JOB_MAX` raised to 80 × 20,015 for the added CONTROL episodes. A primary (ARM) episode cut → incomplete CP2.
- `cp2-compute` adds `stage3_summary.ctrl_dev_report` (CONTROL dev S3 20k / 10k means, clears, deaths, Bombs, ARM/CONTROL
  ratio) — report only, never in the verdict.
- Projection (from M92 CP1 val costs per episode): ARM dev ≈ 0.55M + CONTROL S3 ≈ 0.15M + COMBO ≈ 0.21M per lineage ≈
  0.91M > 0.867M → a few COMBO report episodes are expected to be cut; primary ARM worst case 32 × ~13k + 16 × 20,015 <
  0.866M. M92 total ≤ 3,738,350 + 2.6M = 6.34M ≤ 7.0M.

## CP2 result (under Amendment B) — H92 FALSIFIED

Fan-out run **48510569382** (spec `m92-cp2-20261210`, pinned math env, one job per lineage; 48500 Intel Xeon 6975P-C
46 min, 48600 Intel Xeon 6975P-C 44 min, 48700 AMD EPYC 7763 67 min; per-job hard stop 866,666 held). Gate: prereg
T-20261128-288 + CP1 T-20261128-295 (pass, borderline) + Amendment B T-20261128-303 (`cp2_gate`). All 144 primary ARM
dev episodes and all 48 CONTROL S3 report episodes ran (rc 0); 10 of 48 COMBO report episodes were cut by the hard stop
(48500: 4, 48600: 6, 48700: 0; COMBO runs last, cut first, as preregistered). `cp2/cp2.json` = `m92_long_s3.py
cp2-compute` (manifests checked).

| condition (ARM index 89, dev 42152–42167, policy only, 20k) | value | needed | |
|---|---|---|---|
| S3 Easy dev 20k arm mean | **8,491.75** (8,319.7 / 8,633.7 / 8,521.9) = 0.958 × M87 ARM-71 dev 8,861.31 | ≥ 9,304.38 | ✘ |
| Normal clears | 40 / 48 (11 / 14 / 15) | ≥ 42 | ✘ |
| Easy clears / deaths | 47 / 48, 18 deaths | ≥ 46, ≤ 24 | ✔ |
| Bombs | 0 (144 episodes) | 0 | ✔ |

→ S3 dev 8,491.75 < 8,861.31 → **FALSIFIED** (preregistered). Difficulty [1] / [2] / [1] at every step; fatal outward 0.

**Report (Amendment B, no criterion):** CONTROL (M90 index 89, 10k training cap) on the same dev S3 seeds: 20k arm
mean **9,517.52** (10,471.9 / 9,918.6 / 8,162.1) → ARM / CONTROL **0.892** (ARM lower on 2 of 3 lineages);
10k-truncated ARM 8,015.8 vs CONTROL 8,793.6. Learned-only Stage 3 dev clears: ARM 0 / 48, CONTROL 0 / 48. So the CP1
edge of the 20k-cap ARM over CONTROL (1.060 × on val) does not hold on dev; the 20k Stage 3 training cap is not
credited with any gain. **COMBO-92 (ARM-89 + M81 shield h* = 30), report only, incomplete (38 / 48 episodes):** clears
20 / 38 (48500 7 / 12, 48600 9 / 10, 48700 4 / 16); 20k means 16,762.8 / 19,234.3 / 11,394.75 over the episodes run.
The cut COMBO episodes are the last seeds of the 48500 / 48600 queues (seed order), so the COMBO numbers are not a
dev estimate.

**Decisions:** CP2 + report 2,547,310 (≤ 2.6M) → **M92 total 6,285,660** (≤ 7.0M).
