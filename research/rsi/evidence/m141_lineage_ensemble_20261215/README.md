# M141 — one agent that averages the training lineages (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261215-b.md`, lane B section 1 (supervisor Cycle 100). Driver
`research/rsi/m141_lineage_ensemble.py` (thin wrapper over the pinned `m137_frontier_b89_rows.py` 0312b215) +
`fresh_eval_common.py` (seed scan, sharded runner, collection; shared with M142) + `test_m141_lineage_ensemble.py` (18 tests).

**H141:** inside the frontier stack, one agent that averages the action probabilities of the three lineages clears S3H + S4H
more often than the average single-lineage agent.

## Arms (all in the M121 ARM stack: S30F guard + M112 learned Bomb layer + M98 rule + comb fork; only the policy differs)

- **REF** = LATE-107, one lineage at a time (48500 / 48600 / 48700), exactly M140's K2.
- **ENS3** = the three LATE-107 models averaged.
- **ENS6** = the three LATE-107 + the three B89 models (B89_SHA in m112) averaged with equal weight.

**Averaging rule (fixed).** One `nn.Module` whose forward runs every member on the same observation and returns log(mean of
softmax) for the movement head and for the skill head separately (unmasked, float32, members in fixed order), and the mean
value. Everything downstream is unchanged. It is injected by rebinding `torch_ppo.load_policy` in the episode child, as m112
does. Every member keeps its sha gate, its skill-mask-version check and a check that architecture and observation schema are
the same; the child stops on any difference. No temperature, weights or vote variants.

Implementation note (disclosed): log(mean of softmax) is computed as logsumexp(log_softmax) − log n. It is the same quantity,
but a very small probability cannot underflow to log 0 = −inf, which the pinned shield would read as "this move is masked".

New code for the auditor: the averaging module and its gates, a read-only recorder around evaluate's wall-mask call
(`<seed>.ens.json`: how often each member's own masked argmax differs from the averaged one), arms / seeds / criteria, the
sharded queue and the loader of the committed REF episodes. No pinned file is edited; REF children run no ensemble code.

## Seeds (lane B 169000–169999, scanned free)

CP1 S3H = M140's 168100–168131 (REF = the committed M140 K2 episodes, read only); CP1 S4H 169000–169031; CP2 S3H
169200–169247, S4H 169300–169347; pipelines 169990–169993 (169994–169995 unused). Dev 42152–42167 only at CP2, report only.
No sealed seed.

## Criteria (brief, verbatim)

**Measures.** Value = cap if cleared, else alive frames. Pooled over S3H + S4H, each row weighted equally: Δ = ENS genuine
clear rate − REF genuine clear rate (REF over all three lineages), in percentage points; R = ENS mean value / REF mean value.

**CP1 (224 episodes to run: ENS3 + ENS6 on both rows, REF on S4H).** Chosen arm = higher Δ (tie → higher R; tie → ENS3).
- **OPEN → self-continue:** Δ ≥ +5 pp AND R ≥ 1.02 for the chosen arm AND every reported clear genuine.
- **FALSIFIED (final):** both arms have Δ ≤ 0 or R < 1.00.
- Anything else: miss, no CP2. Finish M142 if it is not done, then END and wake the supervisor.

**CP2 (chosen arm vs REF, new seeds; 48 seeds per row: ENS 96 episodes, REF 288).** CP2 data only; CP1 is not pooled in.
- **SUPPORTED** iff Δ ≥ **+10 pp** AND R ≥ **1.05** AND every reported clear genuine AND the lowest-seed ENS clear of each row
  with a clear replays digest-equal.
- **FALSIFIED** iff Δ ≤ 0 OR R < 1.00. Else INDETERMINATE.
- Report only: the chosen arm on dev S3H + S4H (32 episodes) next to the committed REF dev numbers; no claim from them.

**Report:** per row and per REF lineage: clears, Wilson intervals, deaths; ENS vs the *best* single lineage; a seed-paired
comparison; how often the ENS move differs from each member; override rate; Bombs rule / learned; stock empty at death.
**Mechanism check (report only):** ENS override rate vs REF (a better proposer should be overridden less often).

**Limits.** Three lineages only, so this compares against their average, not against a population of lineages. The REF
episodes share seeds, so their effective number is below 288. M140's S3H REF results were known when this was written: the
REF side of CP1 S3H (33/96) is fixed, the ENS side is new. CP2 uses seeds no stack has played.

**Budget:** ≤ 9.5M decisions (step 0 0.35 + CP1 ≈ 2.8 + CP2 ≈ 5.0), hard 11.4M; jobs ≤ 330 min. CP1 = 9 shards × hard stop
500,375 (25 episodes, the worst case). CP2 + dev = 9 shards with stop = min(shard worst, (11.4M − used − 40,030) // 9),
launched only if 1.10 × the CP1 mean decisions per episode × the largest shard fits under it.

**Fallback:** FALSIFIED → test-time averaging is retired; the single-lineage M121 stack stays. SUPPORTED → audit, then the
averaged agent becomes the candidate for the other weak rows (S5E, S6E, S2H).

## Step 0 checks — PASS (124,025 decisions ≤ 350,000; local 2 cores, pinned math env; library 19ad4ba8…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the sha gates of all six member models OK; the six checkpoints have one schema (612 inputs, 18 moves, 3 skills,
  width 128, skill mask `taisei_skill_mask_v2_respawn`, same parameter shapes). Seed block 169000–169999 free (80,107 seed
  integers, 0 ledger hits).
- Committed REF recount: M140 K2 S3H 33 (14 / 13 / 6), M137 dev S3H 12 (8 / 1 / 3), M136 dev S4H 7 (2 / 4 / 1).
- **REF identity** exact on every field vs M140 K2 S3H 48600 / 168100 and M136 CP2 S4H 48600 / 42152.
- **Three copies of the 48600 model through the averaging code reproduce M140's S3H 48600 / 168100 episode exactly**: all
  15,379 decisions, trace, shield rows, Bomb, learned and comb records; no differing decision.
- Averaging: hand-computed unit test OK (2 members × 3 actions; also probability averaging ≠ logit averaging, no underflow).
- Pipelines (never counted), stage and difficulty checked at every step: ENS3 S3H 169990 no clear, 6,092 frames, 3 deaths;
  ENS3 S4H 169991 genuine clear, 2 deaths; ENS6 S3H 169992 genuine clear, 2 deaths; ENS6 S4H 169993 genuine clear, 1 death. One
  member alone would choose another move on 22–40 % of decisions. Open-loop replays digest-equal 2/2 (ENS3 S3H, ENS6 S4H).
- The `forwards` field in `.ens.json` is unused (always 0).

## Preregistration

**T-20261128-454** (criteria above, committed and pushed before any counted episode). CP1 specs: m141-cp1-20261215-a / -b / -c (shards
0–2 / 3–5 / 6–8 of 9, one job_id; a spec holds at most 3 jobs).

## CP1 — OPEN (chosen arm ENS3): Δ +19.3 pp, R 1.158 → CP2

Fan-out runs **49515343768 / 49515376660 / 49515393020** (9 shards, 49.9–81.9 min: EPYC 9V45 ×2, 9V74, 7763 ×2, Xeon 8573C ×2,
6975P-C ×2); 224/224 rc 0, nothing cut, **2,921,406 decisions**; `collect` → `cp1.json`; `recompute --cp cp1` reproduced; a
separate raw recount (no driver import) gives the same clears, means, Δ and R. Every reported clear is genuine. **T-20261128-457**

| arm | S3H clears / mean value | S4H clears / mean value | Δ | R |
|---|---|---|---|---|
| REF (96 per row; S3H = committed M140) | 33 (14 / 13 / 6) / 13,008.26 | 23 (3 / 11 / 9) / 13,865.74 | – | – |
| **ENS3** (32 per row) | **15** / 14,748.13 | **16** / 16,384.91 | **+19.27 pp** (≥ 5) | **1.158** (≥ 1.02) |
| ENS6 (32 per row) | 6 / 10,370.47 | 14 / 15,434.97 | +2.08 pp | 0.960 |

Clear rates with 95 % Wilson intervals: S3H REF 34.4 % (25.6–44.3), ENS3 46.9 % (30.9–63.6), ENS6 18.8 % (8.9–35.3); S4H REF
24.0 % (16.5–33.4), ENS3 50.0 % (33.6–66.4), ENS6 43.8 % (28.2–60.7).

**Reading.**
- ENS3 vs the *best* single lineage over both rows (48600, 24/64): 31/64. On S3H alone it is only level with the best
  lineages (15 vs 14 and 13 of 32); most of the gain is on S4H (16 vs 3 / 11 / 9).
- Adding the B89 models hurts on S3H (6/32), where B89-COMBO itself is weak (M140: 7/96).
- The chosen arm is the better of two on 32 seeds per row, so expect CP2 to be lower than +19 pp.

Report only: deaths per episode REF / ENS3 / ENS6 S3H 2.57 / 2.47 / 2.75, S4H 2.70 / 2.31 / 2.47. Override rate S3H 6.8 / 5.9 /
5.7 %, S4H 5.4 / 4.2 / 4.4 % (lower for both averaged agents, the direction the mechanism check expects). Stock empty at the life
loss S3H 109/250, 23/80, 15/88; S4H 104/261, 26/74, 22/79. One member alone would choose another move than ENS3 on 25–28 % of
decisions; on ≈ 0.6 % no member agrees with the average. Seed-paired: ENS3's value is above the three-lineage mean of the same
seed on 44 of 64 seeds.

## CP2 (= final) — INDETERMINATE: Δ +7.99 pp (bar +10), R 1.0514 (bar 1.05)

**Launch error (mine), no effect on data.** The first CP2 specs (runs 49532584872 / 49532608884 / 49532630429) gave the largest
shard's stop (923,837) to all nine shards. The seven 46-episode shards have a worst case of 920,690, so the runner refused the
argument after 0.2 s with **0 episodes played** (records kept as `cp2-s2` … `cp2-s8`, rc 1). They were relaunched with stop
920,690 = the preregistered min(shard worst, budget share), same shards, seeds, arms and driver, as `cp2-r2` … `cp2-r8` (runs
49535965820 / 49535989164 / 49536014040). Shards 0 and 1 ran in 49532584872.

416/416 episodes rc 0, nothing cut, 94.6–165.0 min per shard, **5,264,146 decisions**; `collect` → `cp2.json`; `recompute --cp cp2`
reproduced; a separate raw recount gives the same clears, means, Δ and R. Every reported clear is genuine. The lowest-seed ENS3
clears (S3H 169204, S4H 169301) replay open-loop digest-equal (32,324 decisions). CP2 **T-20261128-463**, result **T-20261128-464**.

| arm (fresh seeds) | S3H clears (95 % Wilson) / mean value | S4H clears (95 % Wilson) / mean value |
|---|---|---|
| REF, 144 per row | 41 = 28.5 % (21.7–36.3) / 12,501.58 | 44 = 30.6 % (23.6–38.5) / 14,292.27 |
| – 48500 / 48600 / 48700 (of 48) | 9 / 15 / 17 | 7 / 23 / 14 |
| **ENS3**, 48 per row | **18** = 37.5 % (25.2–51.6) / 13,281.27 | **18** = 37.5 % (25.2–51.6) / 14,890.29 |

| condition | value | bar | met |
|---|---|---|---|
| Δ clear rate | **+7.99 pp** | ≥ +10 pp | **no** |
| R mean value | 1.0514 | ≥ 1.05 | yes (barely) |
| all reported clears genuine | yes | yes | yes |
| lowest-seed clear of each row replays | 2/2 | all | yes |

Not SUPPORTED (Δ), not FALSIFIED (Δ > 0 and R ≥ 1.00) → **H141 INDETERMINATE.**

**Reading.**
- **ENS3 only matches the best single lineage; it does not beat it:** 36/96 vs 38/96 for 48600 (48700 31/96, 48500 16/96). The
  gain over the average comes from not being the weak lineage 48500.
- CP1's +19.3 pp shrank to +8.0 pp on new seeds. Part of that is the REF side: S4H REF cleared 24 % on the CP1 seeds and 31 % on
  the CP2 seeds.
- Which lineage is best is not stable between seed sets (S3H: 48700 is worst at CP1, 6/32, and best at CP2, 17/48). An averaged
  agent removes that choice, which is its practical value here, not a higher ceiling.
- Post hoc, not preregistered (seed-cluster bootstrap, 10,000 draws): Δ 95 % interval −3.1 to +19.1 pp; R 0.96 to 1.15. The data
  are compatible with no effect and with a gain above the bar.

**Mechanism check (report only).** The override rate is lower for ENS3 than for REF on both rows: S3H 5.8 vs 6.7 %, S4H 4.2 vs 5.6 %
(the same direction as at CP1). The averaged proposer is corrected less often, but that only partly turns into clears.

Report only: deaths per episode ENS3 / REF S3H 2.54 / 2.65, S4H 2.52 / 2.62. Confirmed Bombs rule + learned + both: ENS3 S3H 51 +
120 + 5, S4H 82 + 95 + 3; REF (144 eps) S3H 126 + 535 + 7, S4H 224 + 447 + 4. Stock empty at the life loss ENS3 35/122 and 35/121, REF
155/389 and 160/379. One member alone would choose another move than ENS3 on 23–28 % of decisions; on ≈ 0.6 % no member agrees.
Seed-paired, only-ENS3 / only-REF clears vs 48500 / 48600 / 48700: S3H 16/7, 13/10, 14/13; S4H 15/4, 7/12, 11/7.

**Dev (report only, no claim).** ENS3 S3H 8/16 and S4H 4/16 vs the committed REF dev S3H 12/48 (8 / 1 / 3) and S4H 7/48 (2 / 4 / 1).
This is +17.7 pp, larger than on the fresh CP2 seeds; only 16 much-reused seeds, so it does not change the verdict.

**Decisions M141: 8,341,901** (checks 124,025 + CP1 2,921,406 + CP2 5,264,146 + replays 32,324) ≤ 9.5M; 1 of ≤ 2 runs. No sealed
seed touched.
