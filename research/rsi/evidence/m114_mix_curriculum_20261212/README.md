# M114 — merged curriculum on HN-107: S5/S6 Easy phases added to HN's continuation (lane A, LONG)

**Brief:** `claude/taisei-rsi-worker-brief-20261212-c.md` rank 3 (supervisor Cycle 74; dispatched Cycle 75, base
0a65834c). LONG, run 1 of ≤ 2. Driver `research/rsi/m114_mix_curriculum.py`, tests `test_m114_mix_curriculum.py`.

## Preregistration

**H114:** adding S5/S6 Easy phases to HN-107's continuation (keeping the S3 Easy share at 1/2) brings M111's late-stage
gain to the best Hard/Normal learned policy without losing its Hard/Normal or Stage 3 gains → one learned-only policy
that is best on all stages.

**Arms.**

| Arm | What |
|---|---|
| **MIX** | HN-107 per lineage (M110 committed `cp2_model_phase107.pt` of `m110_hn_of_<p>`, model + Adam; gate file == state == M110 runner manifest: 48500 f3510b48…, 48600 37059edd…, 48700 671de96e…; read only) continued on indices **108–131** with M110's HN stack = the M106 ARM-B recipe byte for byte; ONLY the schedule changed: **j mod 8 → 0 S3E, 1 S5E, 2 S3E, 3 S1H, 4 S3E, 5 S6E, 6 S3E, 7 S3N** (S5/S6 TRAIN_CAP 10k, Easy, as M111) |
| **REF** | **HN-107 frozen** (no further training; as M111 used frozen ARM-B-89) |

Per-index schedule (108 mod 8 = 4): 108 S3E, 109 S6E, 110 S3E, 111 S3N, 112 S3E, 113 S5E, 114 S3E, 115 S1H, 116 S3E,
117 S6E, 118 S3E, **119 S3N (CP1)**, 120 S3E, 121 S5E, 122 S3E, 123 S1H, 124 S3E, 125 S6E, 126 S3E, 127 S3N, 128 S3E,
129 S5E, 130 S3E, **131 S1H (CP2)**. Over 108–131: S3E 12, S5E 3, S6E 3, S1H 3, S3N 3; by index 119: S5E 1, S6E 2,
S1H 1, S3N 2.

**Training stack (unchanged).** Pinned `m110_hn_bomb.py` **8199fb56…** (M110's driver, never edited) and through it
`m106_learned_bomb.py` **2e6ad936…**, m90 9ec04264…, tti_shield_bomb c3c14a5b…, tti_shield_ext 4690b012…, m98
f40ef906…: S30F rollouts through `tti_shield_bomb.BombGuard` with the M98 rule ON, aux movement label = the S30F
action on overrides, skill head unforced, executed rule skill stored with its log-prob, skill aux CE λ 1 on 64 uniform
+ 8 label-1 states, FIFO 200k. Rebinds (constants only): the schedule (`m75.stage_of`, `m61.STAGE_OF_PHASE`,
`m67.STAGE_DIFF` of the one stage a phase process trains), **`m61.N_PHASES` 108 → 132** (the recipe's index range
ends at 107; it sets the `--phase` argparse choices and the index of the final `cdir/model.pt` copy — disclosed),
`m61.TRAIN_CAP[5 / 6] = 10,000`, lane-A rollout blocks, names, index range, budget.

**New code (needs the auditor):** a `restore` child = M111's restore (pinned `m111_late_exposure.py` f180d4f7…, its
pure `restore_inputs` reused) with M110 HN's committed phases as the source and HN's per-index (stage, difficulty)
(j mod 4 → S3E, S1H, S3E, S3N): digest-checked replay with the committed Bomb-env steps as executed input, native skill
mask == committed at every row, TRAIN_CAP == the committed phase's max_frames; and `prepare` at index 107 (FIFO window
100..107, skill labels 72..107 = M106 ARM-B 72..89 + M110 HN 90..107; episode counter 0 in the M114 block).

**Evaluation (learned-only, as M110 / M111):** M87 CP2's dev child (deterministic argmax, wall mask on), skill head
UNFORCED (M106's 'unforced' val observer underneath), no shield, no rule; M109's read-only stage observer (pinned
c3e08e47…, fail closed); M106's difficulty stamp; caps **30,000** (S5E / S6E) and **20,000** (S1H, S3N, S3E, S1N, S1E);
value = cap if cleared else alive frames.

**Seeds (lane A 138000–138999 only; scanned free):** rollouts 48500 138000–138199, 48600 138200–138399, 48700
138400–138599. Val S5E 138800–138807, S6E 138810–138817, S1H 138820–138827, S3N 138830–138837, S3E 138840–138847,
S1E 138850–138853 (× 3 lineages); 138800–138999 reserved (never a rollout seed). Pipeline 138990–138999 (checks only).
Dev 42152–42167 only in CP2 (plus the step-0 eval identity re-run of an already committed M110 HN-107 dev episode, as
the brief says); sealed 43000–43099 never; lane B 140000–149999 never. Ledger text hit in the block: T-20261128-347
138123 = numerator of the fraction 138123/8 (M107 s2_dev_mean_value20) — not a seed (classified in the driver).

**Checkpoints and criteria (brief 2026-12-12-c, verbatim):**

| CP | When | Content | Pass |
|---|---|---|---|
| 1 | index 119 | val × 3 lineages, learned-only, MIX-119 vs HN-107; S5E/S6E 30k, S1H/S3N/S3E 20k, S1E | S5+S6 30k mean ≥ **1.20×** AND (S1H+S3N) 20k mean ≥ 0.92× AND S3E ≥ 0.92× AND S1E ≥ 11/12. **Unambiguous** iff ≥ 1.30×, ≥ 0.97×, ≥ 0.97×, 12/12 |
| 2 | index 131 | dev 42152–42167 × 3: MIX-131 on S5E, S6E, S1H, S3N, S3E, S1N, S1E; HN-107 on S5E/S6E (new) — HN-107's S1H / S3N / S3E dev = M110's committed CP2 episodes after one per-lineage identity re-run (digest-equal) | — |

- **SUPPORTED** iff CP2 S5+S6 30k mean ≥ 1.30× HN-107 AND (S1H+S3N) ≥ 0.95× AND S3E ≥ 0.95× AND MIX S1 Normal ≥
  42/48 AND S1 Easy ≥ 46/48. **FALSIFIED** iff CP1 or CP2 S5+S6 ratio < 1.10. Else INDETERMINATE.
- Ratios are ratios of pooled means over the three lineages (CP1: 48 / 48 / 24 episodes per model; CP2: 96 / 96 / 48);
  pure functions `cp1_rule`, `cp2_rule` (tested).
- **Stops:** G6; a CP1 pass that is not unambiguous stops for the supervisor; a CP1 non-pass with S5+S6 ≥ 1.10× is
  INDETERMINATE (stop for the supervisor); CP2 runs only after an M114 CP1 measurement event with
  `cp1_unambiguous: true` (`cp2_gate`, tested).
- **CP2 queue (priority, all criteria):** MIX S5E, S6E, REF S5E, S6E, MIX S1H, S3N, S3E, S1N, S1E (16 dev seeds
  each), after the per-lineage identity re-run of HN-107 on dev S3 Easy 42152 (== M110's committed episode: actions,
  report, tti rows). A cut / failed entry or a failed identity makes CP2 INCOMPLETE (no verdict).
- **Report:** clears per stage, learned Bombs, genuine checks, replay of the lowest-seed learned-only clear per stage
  (M110's replay child rule), report-only comparison with M111 LATE-107 dev S5/S6 (committed).

**Budget:** ≤ 12M decisions, hard stop 14M; ≤ 2 worker runs; by 2026-12-16; jobs ≤ 330 min (chain launch cutoff
4.75 h). Lines: checks ≤ 700,000; CP1 per-job hard stop 2,600,000 (worst 200,704 window + 602,112 training + 2 ×
1,040,660 val = 2,884,136; realistic ≈ 1.7M); CP2 per-job hard stop = min(2,000,000, ⌊(14,000,000 − decisions charged
before CP2) / 3⌋) (`cp2_job_stop`, tested).

**Fallback:** FALSIFIED / INDETERMINATE → keep the specialists (HN-107, LATE-107) and test a multi-head /
stage-conditioned merge later.

## Step 0 / checks (before the preregistration) — PASS, 494,625 decisions

Local, 2 cores, runners' pinned math env (ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41);
library 8bce9b69… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; `validate_rebuilt_sim` PASS), torch 2.9.1 CPU,
Python 3.13.18. `checks/checks.json`:

- **Pins / gates:** m110 8199fb56…, m111 f180d4f7…, m106 2e6ad936…, m109 c3e08e47… (and m90 / m87 / m75 / m61 / m67 /
  tti_shield_bomb / tti_shield_ext / m98 / m97 hashes recorded); HN-98 and HN-107 gates 6/6 (file == state == M110
  runner manifest). Recipe rebinds in effect: `m61.N_PHASES` 132, TRAIN_CAP {1: 20k, 3: 10k, 5: 10k, 6: 10k}, MIX
  schedule 108–131 as preregistered (m61.phase_stage == MIX stage at every index), blocks 138000–138199 /
  138200–138399 / 138400–138599, seed audit clean.
- **Seed scan 138000–138999:** free (21,302 evidence + 27,710 runner files, 0 played overlaps, 0 seed-key ledger hits);
  one ledger text hit, T-20261128-347 138123 = numerator of 138123/8 (classified non-seed).
- **Windows (new restore child):** lineage 48600 at index 107 (100..107) and at index 98 (91..98): 16/16 HN phases
  replayed digest-equal with the committed Bomb-env steps, native skill mask == committed every row, reported
  (stage, difficulty) and TRAIN_CAP == the committed phase (S3E, S1H [3], S3N [2]).
- **Training identity:** M110's OWN pinned HN phase child (`m110.cmd_phase --arm hn`, its blocks / schedule /
  preregistration) on the index-98 work dir built by this driver: indices **99 (S3 Normal) and 100 (S3 Easy)** ==
  M110's committed phases exactly — steps (25,088 each), labels, skill rows, Bomb records (8 / 3 rule Bombs), skill
  summary, torch seed, game seeds, episode index, aux buffer. Index 100's committed rollouts are sampled from the
  index-99 model, so this verifies the index-99 update and the restored window / skill buffer (checkpoint file sha256
  differs only through the embedded library paths; disclosed as in M110 / M111).
- **Smoke phases (MIX phase child, index 108 from the index-107 window, 12,288 decisions each, m61 smoke block):**
  S5 Easy and S6 Easy reported at the reset and every pre-step state, max_frames 10,000, S30F rows ok, skill head
  unforced; rule-Bomb labels == confirmed rule Bombs (S5: 3, with 3 dead-state requests unlabelled; S6: 2).
- **Eval identity:** HN-107 48600, unforced, on M110's committed CP2 dev episode s3n 42152 → actions, report (frames
  10,559, 5 learned Bombs, digest) and tti rows identical (dev seed re-run of an already committed episode, per the
  brief; no new dev information).
- **Pipeline (checks only, never counted):** HN-107 learned-only S5 Easy 138990 (30k): 5,220 frames, difficulty [1],
  stage [5]; S6 Easy 138991: 2,686 frames, difficulty [1], stage [6].

## CP1 (index 119, val × 3 lineages, learned-only) — S5+S6 0.945× < 1.10 → **H114 FALSIFIED (final, as preregistered)**

Spec `m114-cp1-20261212` @ 6eb8f098 → fan-out run **48922616317**: 48500 AMD EPYC 9V74 (2.79 h), 48600 Intel 6975P-C
(2.48 h), 48700 Intel 8370C (3.84 h); all rc 0; windows 100..107 digest-equal; chains 108→131 complete 3/3 (index-131
models committed, unevaluated); 264/264 val episodes complete; difficulty and stage as configured in every episode;
schedule and S30F training rows ok at every index. `cp1-compute` → `cp1/cp1.json`.

| Pooled (3 lineages) | MIX-119 | HN-107 | Ratio | Bar (pass / unambiguous) |
|---|---|---|---|---|
| **S5+S6 30k mean** (48 eps) | 8,173.21 | 8,651.19 | **0.945** | ≥ 1.20 / 1.30 ✘ — **< 1.10 → FALSIFIED** |
| (S1H+S3N) 20k mean (48) | 13,413.88 | 13,133.33 | 1.021 | ≥ 0.92 / 0.97 ✔ |
| S3E 20k mean (24) | 15,307.67 | 14,876.58 | 1.029 | ≥ 0.92 / 0.97 ✔ |
| S1E clears (12) | 12 | 12 | — | ≥ 11 / 12 ✔ |

Report (pooled mean / genuine-reported clears / learned Bombs): S5E MIX 5,908.54 vs 5,698.42 (1.037), 0 / 0 clears;
**S6E 10,437.88 vs 11,603.96 (0.900)**, 0 / 0; S1H 15,407.54 vs 15,872.62, clears 15 / 15; S3N 11,420.21 vs 10,394.04,
clears 3 / 1; S3E clears 9 / 7. Learned Bombs MIX / HN-107: S5E 52 / 68, S6E 52 / 52, S1H 42 / 50, S3N 95 / 83,
S3E 68 / 66. Per lineage S5E / S6E (MIX vs HN-107): 48500 5,766 / 8,682 vs 4,851 / 13,548; 48600 7,078 / 11,684 vs
4,643 / 10,253; 48700 4,882 / 10,948 vs 7,601 / 11,012 — no consistent late-stage gain (two of three lineages up on
S5+S6, 48500 down 21 %). By index 119 MIX had trained 1 S5E and 2 S6E phases.

Context (report only, different val seeds): HN-107's own S5+S6 val level (8,651) is already far above ARM-B-89's in
M111 CP1 (4,695) and close to M111's LATE-98 (7,142) — HN's Hard/Normal training appears to have carried much of the
late-stage gain already, leaving little for three more S5/S6 phases to add.

Integrity note (disclosed; no criterion uses it): `rule_bomb_labels_ok` is false because of ONE of 72 training phases
(48700 index 123, S1 Hard): a rule Bomb requested on a dead pre-step state (death-bomb window) that the game
confirmed (stock −1) is labelled 1. This equals the recipe's label rule (request AND Bomb mask-valid; M106
`check_phase_rows` ok in every phase); only M111's stricter report check (never label a dead-state request) flags it.

Decisions: CP1 jobs charged **5,260,981** (1,719,277 / 1,763,026 / 1,778,678; per-job stop 2.6M held) + checks 494,625
= **M114 5,755,606** (≤ 12M). Per the preregistration (FALSIFIED iff CP1 or CP2 S5+S6 ratio < 1.10): **H114
FALSIFIED (final)**; no CP2, no dev episode. Fallback (brief): keep the specialists (HN-107, LATE-107) and test a
multi-head / stage-conditioned merge later.
