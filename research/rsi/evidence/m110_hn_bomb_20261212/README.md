# M110 — learned Bomb on Hard / Normal phases (HN) vs matched continuation (CONT) from ARM-B-89 (lane A, LONG)

**Brief:** `claude/taisei-rsi-worker-brief-20261212.md` rank 1 (supervisor Cycle 72); the M110 text is brief
2026-12-11-f verbatim. LONG, run 1 of ≤ 2. Driver `research/rsi/m110_hn_bomb.py`, tests `test_m110_hn_bomb.py`.

## Preregistration

**H110:** continuing ARM-B-89 with Stage 1 Hard and Stage 3 Normal phases (S3 Easy share unchanged at 1/2) gives
learned-only Hard / Stage 3 Normal survival ≥ 1.15× the same continuation on M106's schedule, without losing Stage 3
Easy. **Secondary (scale, G7 a):** does M106's own schedule keep improving from 89 to 107?

**Design.** Two arms from M106 ARM-B-89 per lineage (48500 / 48600 / 48700; `cp2_model_phase89.pt` model + Adam,
gate file == state == M106 runner manifest: 48500 a64701f3…, 48600 49891ff2…, 48700 e1cdcdd7…; read only), indices
90–107, the same rollout block and torch seeds per index (M106 uses 3 episodes per phase, so the episode counter and
the game seeds coincide per index in both arms):

| Arm | Schedule of indices 90–107 |
|---|---|
| **CONT** | M106's schedule continued: even → S3 Easy, odd → S1 Normal (S3E 9, S1N 9) |
| **HN** | j mod 4: 0 → S3 Easy, 1 → S1 Hard, 2 → S3 Easy, 3 → S3 Normal (S3E 9, S1H 4, S3N 5; by index 98: S1H 2, S3N 2) |

Training stack = M106 ARM-B byte for byte (pinned `m106_learned_bomb.py` **2e6ad936…**, the committed successor of
69ec8777 at 4a3a75ef — CP2 report fields only; disclosed, as M111 pins it): S30F rollouts through
`tti_shield_bomb.BombGuard` with the M98 rule ON (pinned c3c14a5b…), aux movement label = the S30F action on overrides,
skill head unforced, executed rule skill stored with its log-prob, skill aux CE λ 1 on 64 uniform + 8 label-1 states,
FIFO 200k. ONE variable differs between the arms: the (stage, difficulty) of a phase; rebinding is constants only
(`m75.stage_of`, `m61.STAGE_OF_PHASE`, `m67.STAGE_DIFF` of the one stage a phase process trains). Training caps are the
recipe's (S3 / S1 unchanged). FIFO window at index 90 = ARM-B's own 82..89 through the pinned lane-B M111
`prepare` / `restore` code (`m111_late_exposure.py` **f180d4f7…**, never edited; only the CP1 runner and the checks
use it): digest-checked replay of ARM-B's committed steps logs with the committed Bomb-env steps.

**Evaluation (learned-only, as M111):** M87 CP2's dev child (deterministic argmax, wall mask on), skill head UNFORCED
(native mask, stock-masked; M106's 'unforced' val observer underneath, report only), no shield, no rule, M109's
read-only stage observer (pinned c3e08e47…, fail closed), M106's difficulty stamp (Hard name); cap 20,000;
value = 20,000 if cleared else alive frames.

**Seeds (lane A 137000–137999 only; scanned free, see checks):** rollouts 48500 137000–137199, 48600 137200–137399,
48700 137400–137599 (both arms). Val S1 Hard 137800–137807, S3 Normal 137850–137857, S3 Easy 137900–137907, S1 Easy
137950–137953 (× 3 lineages). Pipeline 137990–137999 (checks only, never counted). Dev 42152–42167 only in CP2;
sealed 43000–43099 never.

**Checkpoints and criteria (brief 2026-12-11-f, verbatim):**

| CP | When | Content | Pass |
|---|---|---|---|
| 1 | index 98 | val × 3, HN-98 vs CONT-98 | (S1H + S3N) 20k mean (48 eps/arm) ≥ **1.08×** AND S3 Easy ≥ 0.95× AND HN S1 Easy ≥ 11/12. **Unambiguous** iff ≥ 1.12×, ≥ 0.98×, 12/12; otherwise a pass stops for the supervisor |
| 2 | index 107 | dev 42152–42167 × 3, HN-107 vs CONT-107: S1 Hard, S3 Normal, S3 Easy, S1 Normal, S1 Easy (20k) | — |

- **SUPPORTED (H110)** iff CP2 (S1H + S3N) dev mean ≥ 1.15× CONT-107 AND S3 Easy ≥ 0.95× CONT-107 AND HN S1 Normal
  ≥ 42/48 AND HN S1 Easy ≥ 46/48. **FALSIFIED** iff CP1 or CP2 (S1H + S3N) ratio < 1.03. Else INDETERMINATE (a CP1
  non-pass with ratio ≥ 1.03 stops for the supervisor).
- **Scale (secondary, preregistered):** SUPPORTED iff CONT-107 S3 Easy dev 20k mean ≥ 1.05 × 13,576.00 (= 14,254.80)
  AND clears ≥ 14/48; FALSIFIED iff < 13,576.00; else INDETERMINATE.
- Ratios are ratios of pooled arm means (all lineages); pure functions `cp1_rule`, `cp2_rule`, `scale_rule` (tested).
- CP2 queue (priority): HN S1H, S3N, S3E, CONT S1H, S3N, S3E, HN S1N, S1E (criteria + scale), then CONT S1N, S1E
  (report only, cut first by the hard stop). A cut criteria entry makes CP2 INCOMPLETE (no verdict).
- **Report:** clears per stage / difficulty, learned Bombs per block, skill requests within 30 decisions before deaths,
  deaths by class, stay / action-change shares, S30F override rate and rule Bombs per training phase, genuine-clear
  checks (native flags via M97's observer) and an open-loop replay of the lowest-seed learned-only HN S1 Hard and S3
  Normal dev clears, if any. CONT-98 / CONT-107 summaries are committed promptly (lane B's M111 uses CONT-107 dev
  S3 Easy as a report-only drift reference).

**Budget:** ≤ 11M decisions, hard stop 13M; ≤ 2 worker runs; by 2026-12-15. Checks ≤ 650k; CP1 per lineage job
hard stop 2,225,000 (window 200,704 + 2 chains 903,168 + 56 val episodes worst 1,120,840; realistic ~1.75M);
CP2 per lineage job hard stop 1,900,000 (realistic ~1.4M primary + report); total worst 0.65 + 6.675 + 5.7 = 13.0M.
Jobs ≤ 330 min (chain launch cutoff 5.0 h).

**Stops:** G6. Self-continue to CP2 only on an unambiguous CP1 event (`cp2_gate`, tested). Fallback: if H110
FALSIFIED, harder-difficulty phases do not transfer to learned-only play at this budget; report.

## Step 0 / checks (before the preregistration; local, runners' pinned math env; all PASS) — `checks/checks.json`

493,052 decisions (hard stop 650,000). Local library 7e748073… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12;
validate_rebuilt_sim PASS), torch 2.9.1 CPU, Python 3.13.18, ATEN_CPU_CAPABILITY=default / MKL_CBWR=COMPAT /
ONEDNN_MAX_CPU_ISA=SSE41.

- **Pins / gates:** m106 2e6ad936…, m109 c3e08e47…, m111 f180d4f7… (all recorded in checks.json with the rest of the
  stack); ARM-B gates 6/6 (index 80 / 89 × 3 lineages: file == state == M106 runner manifest).
- **Seed scan 137000–137999:** free (18,199 evidence + 18,896 results files, 0 played overlaps). Ledger text hits are
  not seeds: T-20261128-233 `t76_alive` 137473 (a frame count) and T-20261128-356's "lane A 137000-137999 never"
  reservation text.
- **Window restores (pinned M111 prepare / restore) of 48600 at index 89 (82..89) and at index 80 (73..80):**
  digest-equal, 16 phases.
- **Training-child identity (CONT wiring, `--identity` = M106's blocks):** indices 81 and 82 of ARM-B 48600 from its
  committed index-80 state reproduce M106's committed phases exactly: steps (25,088 each), labels, skill rows, Bomb
  record (index 82: 2 rule Bombs), skill summary, torch seeds 4860081 / 4860082, game seeds 136277–136279 /
  136280–136282. Index 82's rollouts come from the index-81 model, so this verifies the update. Model-file sha256 is
  not comparable across machines (checkpoints embed library paths; as M111).
- **HN smoke phases at index 90 from the index-89 window (8,192 decisions each, m61 smoke block):**
  S1 **Hard**: stage 1 every row, reported difficulty [3] at every pre-step state, phase meta difficulty 3, S30F rows ok,
  override 3.2 %, **0 rule Bombs** (label check vacuous — disclosed). S3 **Normal**: stage 3, reported [2], meta 2, rows
  ok, override 6.6 %, **2 rule Bombs (steps 867, 5645) → labels 1 exactly there**, no dead-state labels.
- **Evaluation-child identity:** ARM-B-80 48600 unforced on M106's committed val episode s3e 136800 — actions, report
  (7,022 frames, 3 deaths) and TTI rows identical.
- **Pipeline (ARM-B-89 48600, learned-only, not counted):** S1 Hard 137990 — 11,585 frames, 3 deaths, 3 learned Bombs,
  difficulty [3], stage [1]; S3 Normal 137991 — 6,477 frames, 3 deaths, 2 learned Bombs, difficulty [2], stage [3].

## CP1 result (index 98, val × 3 lineages, learned-only) — `cp1/cp1.json` — **PASS, unambiguous → self-continue to CP2**

Fan-out run **48870692752** (spec @ 8bf5ca3d): 48500 Intel 6975P-C 2.05 h, 48600 Intel 6975P-C 2.04 h, 48700 Intel
6975P-C 1.97 h; rc 0; both chains 90→107 complete in all lineages (index-107 models saved for CP2); every val episode
present (168 of 168). Integrity: difficulty and stage as configured at every state, training rows ok, rule-Bomb labels
exact in every phase, schedule (stage, difficulty, reported difficulty) as preregistered for 90..98, windows ok.
`m110_hn_bomb.py cp1-compute` reproduces cp1.json from the committed runner outputs.

| Criterion | HN-98 | CONT-98 | Ratio | Bar (pass / unambiguous) |
|---|---|---|---|---|
| (S1 Hard + S3 Normal) 20k mean, 48 eps/arm | **12,602.00** | 9,160.33 | **1.3757×** | ≥ 1.08 / ≥ 1.12 ✔ |
| S3 Easy 20k mean, 24 eps/arm | 15,238.13 | 14,216.58 | **1.0719×** | ≥ 0.95 / ≥ 0.98 ✔ |
| HN S1 Easy clears | **12/12** | (12/12) | — | ≥ 11 / 12 ✔ |

**Report (val, learned-only, own skill head):**

| Block | HN-98 clears / mean / Bombs | CONT-98 clears / mean / Bombs |
|---|---|---|
| S1 Hard (24) | **9** / 13,394.6 / 41 | 2 / 10,225.9 / 30 |
| S3 Normal (24) | **3** / 11,809.4 / 99 | 0 / 8,094.8 / 62 |
| S3 Easy (24) | **8** / 15,238.1 / 50 | 4 / 14,216.6 / 44 |
| S1 Easy (12) | 12 / 20,000 / 1 | 12 / 20,000 / 3 |

Per lineage (S1H / S3N / S3E 20k mean), HN vs CONT: 48500 14,220 / 12,060 / 15,058 vs 11,112 / 8,173 / 15,445;
48600 13,360 / 11,838 / 14,954 vs 9,892 / 7,916 / 13,397; 48700 12,604 / 11,530 / 15,703 vs 9,674 / 8,196 / 13,807 —
HN is higher on S1 Hard and S3 Normal in all three lineages (S3 Easy 2 of 3). All Bombs above are the policy's own
(learned-only; no shield, no rule) and natively confirmed. Stay share 0.68–0.79 in both arms (no freeze).
Training (indices 90–107, 3 lineages): HN S3 Easy phases 27 (rule Bombs 50, S30F override 2.9 %), S3 Normal 15
(89, 5.4 %), S1 Hard 12 (18, 4.0 %); CONT S3 Easy 27 (42, 2.9 %), S1 Normal 27 (0, 1.5 %).

**CONT-98 summary (matched-budget continuation of ARM-B-89 on M106's schedule; report only, for lane B's M111):**
S3 Easy val 4/24 clears, 20k mean 14,216.58; S1 Hard 2/24, 10,225.9; S3 Normal 0/24, 8,094.8; S1 Easy 12/12.

**Decisions:** CP1 jobs 5,247,264 (1,749,921 / 1,736,196 / 1,761,147; per-job hard stop 2,225,000 held) + checks
493,052 = **5,740,316** of 11M. CP2 (dev 42152–42167 × 3, HN-107 vs CONT-107, queue as preregistered, per-job hard
stop 1,900,000) follows in this session; projected ≈ 1.5M primary + 0.4M report per job from the CP1 episode lengths.

## Replay child (report only; added after the CP1 event, before any CP2 result)

`m110_hn_bomb.py replay` (new, report only; pins M97's read-only native observer `m97_s3_clear_confirm.py`
dfb0df97…, never edited): open-loop replay of a committed M110 learned-only episode in a fresh process (native
TaiseiEnv, the episode block's stage / difficulty, 20k cap, executed (movement, skill) actions from the trace);
compares digest / frames / deaths / cleared with the committed report and applies `genuine_learned` (M97's checks with
learned Bombs allowed and native Bombs == reported Bombs). It serves the preregistered report item "replay of the
lowest-seed learned-only HN S1 Hard and S3 Normal dev clears". No criterion uses it; the CP2 runners (spec @ e4eeae96)
do not call it. Plumbing check on the committed CP1 val clear HN-98 48500 S1 Hard 137800 (`replay_check/`):
digest-equal, 12,527 steps, 2 deaths, 4 learned Bombs natively == reported, **genuine** (WON, stage_clear 1,
game_over 0, difficulty 3, no continues / practice); 12,527 decisions.

## CP2 result (index 107, dev 42152–42167 × 3 lineages, learned-only) — `cp2/cp2.json` — **H110 SUPPORTED; scale secondary FALSIFIED**

Fan-out run **48893374575** (spec @ e4eeae96, gate = CP1 event T-20261128-364): 48500 Intel 6975P-C 86 min
(1,757,891), 48600 Intel Platinum 8573C 131 min (1,796,589), 48700 Intel 6975P-C 85 min (1,689,653); rc 0; all 480
dev episodes present, **nothing cut**, 0 failed (report entries complete too). Integrity: difficulty and stage as
configured at every state. `m110_hn_bomb.py cp2-compute` reproduces cp2.json from the committed runner outputs.

| Criterion (preregistered) | HN-107 | CONT-107 | Ratio / count | Bar |
|---|---|---|---|---|
| (S1 Hard + S3 Normal) 20k mean, 96 eps/arm | **12,216.97** | 8,194.18 | **1.4909×** | ≥ 1.15 ✔ (FALSIFIED < 1.03) |
| S3 Easy 20k mean, 48 eps/arm | 13,991.17 | 11,235.15 | **1.2453×** | ≥ 0.95 ✔ |
| HN S1 Normal clears | **42/48** | — | — | ≥ 42 ✔ (**exactly at the bar**) |
| HN S1 Easy clears | **48/48** | — | — | ≥ 46 ✔ |

→ **H110 SUPPORTED (final).**

**Scale secondary (preregistered):** CONT-107 S3 Easy dev 20k mean **11,235.15**, clears **2/48** < 13,576.00
(ARM-B-89's dev mean) → **FALSIFIED (final)**: continuing M106's own schedule from 89 to 107 does not keep
improving; it regresses learned-only Stage 3 Easy by 17 %.

**Report (dev, learned-only, own skill head; Bombs natively confirmed):**

| Block | HN-107 clears / mean / Bombs | CONT-107 clears / mean / Bombs |
|---|---|---|
| S1 Hard (48) | **26** / 14,718.6 / 104 | 4 / 9,080.9 / 22 |
| S3 Normal (48) | **2** / 9,715.3 / 166 | 0 / 7,307.5 / 77 |
| S3 Easy (48) | **9** / 13,991.2 / 111 | 2 / 11,235.1 / 67 |
| S1 Normal (48) | 42 / 18,475.8 / 14 | 45 / 19,248.8 / 1 (report) |
| S1 Easy (48) | 48 / 20,000 / 0 | 47 / 19,774.1 / 1 (report) |

Per lineage (S1H / S3N / S3E 20k mean), HN vs CONT: 48500 15,993 / 8,272 / 13,261 vs 11,105 / 7,689 / 11,842;
48600 14,593 / 11,840 / 16,101 vs 7,834 / 7,548 / 11,841; 48700 13,570 / 9,034 / 12,612 vs 8,304 / 6,686 / 10,023 —
HN higher on all three blocks in all three lineages. HN S1 Normal is lower than CONT's (42 vs 45 clears; 48600
12/16). Stay share 0.66–0.78 (no freeze).

**Reading (report only):** relative to the frozen parent ARM-B-89 (M106 CP2 dev, same seeds): HN-107 S3 Easy 13,991 vs
13,576 (1.03×; clears 9 vs 10/48) and S1 Hard 14,719 / 26 clears vs M106's 10,196 / 5 — so most of HN's S3 Easy margin
over CONT is CONT's drift (scale FALSIFIED), while the Hard gain is real against both. **CONT-107 dev S3 Easy =
11,235.15 (2/48 clears)** is the matched-budget drift reference lane B's M111 asked for.

**Replays (preregistered report item; `replay/`):** lowest-seed learned-only HN-107 dev clears, open-loop, fresh
process, M97 native observer: **S1 Hard 42152 / 48500** — digest-equal, 12,780 steps, 0 deaths, 2 learned Bombs
(native == reported), **genuine** (WON, stage_clear 1, game_over 0, difficulty 3); **S3 Normal 42158 / 48700** —
digest-equal, 16,663 steps, 2 deaths, 2 learned Bombs, **genuine** (difficulty 2). The other reported clears were not
re-checked natively (report counts are the env's `cleared` = native WON at termination).

**Decisions M110: 11,026,419** = checks 493,052 + CP1 5,247,264 + CP2 5,244,133 + replays 41,970 (val plumbing
12,527 + 12,780 + 16,663). That is 0.24 % above the 11M budget and below the 13M hard stop (every per-job hard stop
held). 1 worker run of ≤ 2.
