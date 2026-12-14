# M132 — frontier S5/S6 stack on the old rows S3 Easy / S2 Normal / S4 Easy (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261214-d.md`, lane A, M132 (supervisor Cycle 93). Driver
`research/rsi/m132_old_rows.py` (thin wrapper) + `research/rsi/test_m132_old_rows.py` (18 tests).

**H132:** the M121 ARM stack (LATE-107-COMBO + combined fork) clears more Stage 3 Easy / Stage 2 Normal / Stage 4 Easy
dev games than the M75-107 BOMB stack that holds those rows. One claim per stage.

## Arms (deterministic, mask on, 20k cap; per lineage 48500 / 48600 / 48700)

| arm | cand | model | stack |
|---|---|---|---|
| REF (`bomb107`) | `m75_arm_of_<p>` | M75 index-107 (M85 committed manifest gate) | S30F (v1 fork) + pinned M98 rule, skill head forced 0 = M112's REF child = the M100 / M103 / M107 BOMB stack |
| ARM (`comb`) | `m132_comb_of_<p>` | LATE-107 (M115 pinned sha AND M111 runner manifest) | S30F on `tti_fork_comb` (M121 `install_comb`, imported) + pinned M98 rule + M112 learned-request layer = M121's ARM child |

Both arms run through the pinned M112 harness (M98 child → M93 child, M97 observer, M104 stage observer). M121
rebinds M112 at import; M132 snapshots M112's namespace first and restores it before its own bind (M123's pattern).
No pinned file is edited: m112 4f580ac7, m115 6ac5d535, m121 4c46d14c, tti_fork_comb 6711c4e3, tti_fork2 3e2597d1,
tti_fork_tele 93599bb2, m103 d87ef01e, m107 e1bb8f7d, m100 648205c6, m98 f40ef906, tti_shield_bomb c3c14a5b,
tti_shield_ext 4690b012, oracle_lookahead 558d2791.

Disclosed differences from the committed REF episodes: M112's REF child records the M104 stage observer
(`.stage.json`); M103 / M107 used their own read-only observer (`.stageobs.json`), M100 none. Step 0 proves the
trajectories and all records equal.

## Seeds (lane A block 156000–156999; scanned free before the preregistration)

- CP1 val: S3E 156000–156007, S2N 156100–156107, S4E 156200–156207 × 3 lineages × 2 arms = 144 episodes.
- Step-0 pipeline (ARM, lineage 48600): 156990 (S3E), 156991 (S2N), 156992 (S4E).
- Dev 42152–42167: step-0 identity re-runs of committed episodes only; CP2 only on stages opened by a succeeded M132
  CP1 measurement (ARM on each; REF on S3E only).
- Seed scan: 0 evidence hits, 0 ledger seed-key hits. One ledger text hit is excused and disclosed:
  T-20261128-92 `metrics.decisions_per_candidate.child_48700` = 156999 (a decision count, not a seed; 156999 is not used).

## Criteria (brief 2026-12-14-d, verbatim in substance)

CP1 per stage (ratio = ARM 20k mean / REF 20k mean; clears genuine):
- OPEN (unambiguous) iff ratio ≥ 1.04 AND ARM clears ≥ REF clears → CP2 for that stage.
- BORDERLINE iff not open but ratio ≥ 1.00 AND ARM clears ≥ REF − 1 → closed INDETERMINATE.
- FALSIFIED iff ratio < 1.00 OR ARM clears ≤ REF − 2.
- No stage opens → stop (FALSIFIED if all stages are).

CP2 per opened stage (dev 42152–42167 × 3; ARM 48; REF = committed M107 CP2 S2N / M103 CP2 S4E dev episodes, REF run on
dev for S3E):
- SUPPORTED iff ARM genuine clears ≥ REF + 3 AND ARM mean ≥ 1.02 × REF AND every ARM reported clear genuine AND the
  lowest-seed ARM dev clear (ties: lowest lineage) replays open-loop digest-equal.
- FALSIFIED iff ARM clears < REF clears OR ratio < 0.98; else INDETERMINATE.

Budget ≤ 5.0M decisions, hard stop 6.0M; checks ≤ 350,000; CP1 3 jobs × 961,000; CP2 launch rule in `cp2_launch`.

## Step 0 checks — PASS (143,478 decisions ≤ 350,000; local 2 cores, pinned math env; library 46d134a0…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU)

`checks/checks.json` (driver sha 22fe5a86…):
- Pins all match; model gates OK for all 6 candidates; committed runner manifests intact (M103 / M107 CP2 × 3 lineages,
  M100 run-48600, M121 CP2 cp2-48600); seed block 156000–156999 free.
- **REF identity exact on every field** (report, decisions, value, cap, seed, stage, model sha, difficulty, guard rows,
  overrides, fallbacks, mechanism, trace, shield, Bomb and M97 records, stage observer values / snapshots):
  - M103 CP2 S4E dev 48600 / 42152 (clear, 16,797 frames);
  - M107 CP2 S2N dev 48600 / 42152 (clear, 12,531 frames);
  - M100 S3E 48600 / 125000 (3 deaths, 10,345 frames).
- **ARM identity exact** vs committed M121 CP2 ARM S3N 48600 / 42152 on every field incl. learned, stage and comb
  records (clear, 16,373 frames, 3 Bombs).
- ARM pipelines (lineage 48600): S3E 156990 clear (16,304 frames, 1 Bomb, telegraph seen on 392 decisions); S2N 156991
  clear (13,632, 1 death); S4E 156992 3 deaths (13,780). Stage + difficulty observers every step, learned trace check
  and comb sync checks (every 10th decision) OK. Pooled confirmed Bombs: 1, requested by the rule and the learned head
  at the same decision (`both`) — the only Bomb in the three pipelines (disclosed).
- Open-loop replays of the three pipeline episodes digest-equal 3/3.

## Preregistration

**T-20261128-426 @ 3cd916e1** (criteria above, verbatim from the brief). Spec m132-cp1-20261214 @ f2bfd85d.

## CP1 — all three stages OPEN (self-continue to CP2)

Fan-out run **49182447883** (cp1-48500 AMD EPYC 9V74 57.0 min, cp1-48600 Xeon 6975P-C 49.3 min, cp1-48700 EPYC 7763
72.2 min); 144/144 rc 0, nothing cut, **2,204,709 decisions**; `collect` → `cp1.json`; `recompute --cp cp1` reproduced.

| stage | REF mean (M75-107 BOMB) | ARM mean (M121 stack) | ratio | genuine clears REF / ARM | verdict |
|---|---|---|---|---|---|
| S3E | 17,372.79 | 19,707.21 | **1.134** | 16 / **23** | OPEN |
| S2N | 18,190.21 | 19,492.04 | **1.072** | 19 / **23** | OPEN |
| S4E | 18,589.21 | 19,681.92 | **1.059** | 18 / **23** | OPEN |

All reported clears genuine. Per lineage ARM clears 7 / 8 / 8 (S3E), 8 / 7 / 8 (S2N), 7 / 8 / 8 (S4E); every lineage
and stage ≥ REF.

Report only: deaths REF / ARM S3E 47 / 13, S2N 29 / 24, S4E 41 / 26; confirmed Bombs REF rule 25 / 4 / 7 vs ARM
rule + learned + both 16 + 48 + 3 / 3 + 17 / 5 + 34; override rate REF 3.8 / 2.7 / 3.1 % vs ARM 3.8 / 2.9 / 2.9 %.

`cp2-launch`: used 2,348,187 (checks 143,478 + CP1 2,204,709); pairs per job = S3E REF + S3E / S2N / S4E ARM (64 dev
episodes); per-job stop **1,197,256** (worst 1,280,960; 6.0M − used − reserve 60,045, ÷ 3); projections 1,052,476 /
1,054,234 / 1,011,946 ≤ stop → ok.

## CP2 — all three stages SUPPORTED (final)

CP1 measurement **T-20261128-432 @ 899dcccd** (succeeded, cp2_stages S3E / S2N / S4E) opened CP2. Spec @ d047e78a →
fan-out run **49192861145** (all three jobs Intel Xeon 6975P-C: 89.1 / 82.5 / 84.1 min); 192/192 rc 0, nothing cut,
**3,010,636 decisions** (per-job stop 1,197,256 held). REF on S2N / S4E = the committed M107 / M103 CP2 dev episodes
(runner manifests checked; recount S2N 33/48, S4E 38/48 = brief); REF on S3E run on dev here. `collect --cp cp2`
replayed the lowest-seed ARM dev clear of every stage open-loop (48,832 decisions); `recompute --cp cp2` reproduced.

| stage | REF dev mean | ARM dev mean | ratio | genuine dev clears REF / ARM | lowest ARM clear replay | verdict |
|---|---|---|---|---|---|---|
| S3E | 17,581.04 | 19,847.69 | **1.129** | 31 / **47** (+16) | 42152 / 48500, digest-equal | **SUPPORTED** |
| S2N | 17,265.38 (M107) | 18,840.25 | **1.091** | 33 / **41** (+8) | 42152 / 48500, digest-equal | **SUPPORTED** |
| S4E | 18,870.56 (M103) | 19,471.38 | **1.032** | 38 / **43** (+5) | 42152 / 48500, digest-equal | **SUPPORTED** |

All ARM reported clears genuine (M97 checks + M104 stage check). Per lineage ARM dev clears: S3E 16 / 16 / 15,
S2N 12 / 14 / 15 (REF 12 / 8 / 13), S4E 15 / 14 / 14 (REF 12 / 15 / 11).

Report only (dev): deaths REF / ARM S3E 95 / 32, S2N 75 / 63, S4E 67 / 59; confirmed Bombs REF rule 66 / 6 / 12 vs ARM
(rule / learned / both) 24 / 94 / 4, 4 / 38 / 0, 13 / 49 / 0; Bomb stock empty at death REF 1 / 0 / 0 vs ARM 8 / 1 / 2;
override rate REF 4.4 / 2.7 / 2.9 % vs ARM 3.7 / 2.8 / 2.8 %.

**M132 decisions: 5,407,655** = checks 143,478 + CP1 2,204,709 + CP2 3,010,636 + replays 48,832. That is 8.2 % over the
5.0M budget (all three stages opened, so CP2 ran 192 episodes) and under the 6.0M hard stop, as the preregistered
launch rule required.

Caveats: a stack comparison (model, learned Bomb head and fork all differ), not a single-variable ablation. The m132
wrapper, and tti_fork_comb / m121, need the auditor (LIGHT for m132) before any stage counts.
