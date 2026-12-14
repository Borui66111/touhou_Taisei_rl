# M76 (G6 LONG, lane B) — oracle-safe pickup teacher T76 → anchored student (P2)

Brief: `claude/taisei-rsi-worker-brief-20261209.md` task M76 (rank 2; supervisor Cycle 45, lane B). Driver:
`research/rsi/m76_safe_pickup_teacher.py`; tests `research/rsi/test_m76_safe_pickup_teacher.py`.

## Preregistration (M76 preregistration; ledger experiment_plan citing M76)

**Hypothesis H76 (brief verbatim):** M74's T_B (persistent gate, pull w = .048 toward y 140) reaches the auto-collect
line (15.6 % of alive time above y 160) but dies (8/12 clears, 24 deaths), so its pickups fell (0.92×). Vetoing T_B's
move wherever the simulator oracle shows a hit within 60 decisions keeps the pull and removes the deaths; its labels on
the student's own states then teach the anchored student to collect more without losing clears (first learned P2
progress).

**Teacher T76 (new labelling method → auditor DEEP before any result counts; no core module edited).** At decision
state s: a_B = T_B(s) (M74's `m74_gate_teacher.py`, byte-identical, sha256 `ab7034c3…`, bound to variant `tb`,
w = .048), a_3 = v3-m3(s) (m58.v3m3). a_B = a_3 → a_3. Otherwise one child is forked with
`oracle_lookahead.fork_lookahead` (unchanged, sha256 `558d2791…`, hit rule `alive_drop`, one child) that plays a_B and
then T_B, 60 decisions in total (one decision = one frame); no hit → a_B, hit → a_3. Implementation facts fixed here:
- The child policy is supplied by binding the module-level name `oracle_lookahead.continuation` (which
  `fork_lookahead` calls) to `m76.t76_continuation` inside M76 labelling processes only; `fork_lookahead` and
  `is_hit(alive_drop)` are called unchanged. The child stops at its first hit or when the episode ends; an episode end
  without a hit (stage clear) counts as no hit.
- The child steps the native env class directly (`native_rl.env.TaiseiEnv.step`), so the parent's read-only observers
  (M56 difficulty, pickup meter, M73 shadow counters) never see lookahead frames; the parent continues unchanged after
  the fork (checked in the veto test).
- Masking: as a policy (CP1) a_B, a_3 and every continuation move are masked first maxima under the evaluation wall
  mask (M73/M74 teacher-episode convention); as a labeller of student states (CP2) a_B / a_3 are the unmasked first
  maxima (M73/M74 aux-label convention); the continuation is masked as in CP1.
- Labelling processes run single-threaded (`oracle_nothreads` shim + `TAISEI_LOG_ASYNC=0` + 1 BLAS/OMP thread);
  `fork_lookahead` fails closed if the process has more than one thread.
- Every lookahead decision is charged.

**Tests before this preregistration (`checks/checks.json`, all PASS):**
- pins: m74 / m73 / m72 / m70 / m67 / m61, `oracle_lookahead.py`, `pickup_meter.py` sha256 OK; M74's fixture check
  with T_B bound on M73's 880 committed states PASS (G1 false 213/213 bit-identical to v3-m3, G1 true 667/667 within
  1e-9 of the frozen T_B copy).
- label = a_3 whenever a_B = a_3: unit rule + the pipeline episode (forks 2,671 = decisions with a_B ≠ a_3, 2,671).
- **veto on a committed known-hit state** (`checks/veto_test.json`): M74's committed T_B episode seed 103000 replayed to
  decision 4,495 (post states checked against the committed trace on every decision; rule fixed in
  `known_hit_state`: first hit whose decision hit − 30 is alive, has T_B ≠ v3-m3 and executed T_B, no hit in
  between); a_B = 0 (T_B), a_3 = 16; the fork child hits at step 31 = the committed hit (decision 4,525) → veto fires,
  label = a_3; the parent's next step reproduces the committed post state.
- **fork child = fresh-process replay on 20 states** (`checks/fidelity.json`; 10 vetoed + 10 uniform non-vetoed forks
  of the pipeline episode, `random.Random(7600)`): a plain process (no shim, no fork) resets seed 110500, replays the
  executed moves (post states checked every decision), recomputes a_B / a_3 and runs the same continuation in-process:
  hit, hit step, frames, digest-sequence sha256 and move-sequence sha256 equal the fork child's on **20/20**.
- seeds: block 110000–110999 (lane B owns 110000–119999) collision-free: 0 overlaps in 7,065 evidence files / 30,134
  seed integers, 0 ledger seed-key hits, 0 used / forbidden range overlaps (incl. M73's 102000–102999, M74's
  103000–103999 and lane A's 104000–109999).
- **disclosed pre-prereg pipeline episode** (T76, check seed 110500, not a CP1 seed, used by no criterion): cleared,
  2 deaths, 1,225 pickups, alive share above the line 17.9 % (2,037 / 11,392), 11,534 decisions, 2,671 forks
  (23.2 % of decisions), 113 vetoes (4.2 % of forks), 155,850 lookahead decisions, 186 s. Nothing was changed after it
  except the CP1 budget constants below (the checks ran on a driver revision that differed only there).
- checks decisions: **216,166** (pipeline 167,384 incl. lookahead; veto test 4,527; fidelity 44,255).

**Seeds.** CP1 teacher check: **110000–110011** (Stage 1 Easy, 20k cap), same seeds for every teacher. CP2 reuses M72's
rollout seeds 85000+ (48500) / 100000+ (48600) / 101000+ (48700) and val 96400–96403 (matched CONTROL, as the brief
allows). CP3: dev 42152–42167. Sealed 43000–43099 and lane A's 104000–109999 never touched.

**Checkpoints (thresholds brief verbatim).**

| CP | Content | Pass threshold (all) | Budget |
|---|---|---|---|
| 1 | Teacher check, Stage 1 Easy 20k, mask on, deterministic, meter on, seeds 110000–110011: v3-m3 and T76 as policies (M74's teacher-episode procedure: `torch_ppo.evaluate` planner path, M56 difficulty observer, pickup meter, M73 shadow counters with T_B bound) | T76 pooled pickups ≥ **1.30 × v3-m3**; T76 clears ≥ **11/12**; T76 deaths ≤ v3-m3 deaths + **4**; T76 alive share above the line (y < 160) ≥ **3 %** | line 2.5M; hard stop **2.75M** |
| 2 | Student = M74 CP2's design (M72 CONTROL recipe: E28r parents, Stage 1 Easy all 6 phases, β 0, rollout seeds 85000+/100000+/101000+, torch seeds 100 p + j + 1,000,000, λ_aux 1, FIFO 200k from the rebuilt M54 aggregate) with the new states' aux labels from **T76** (unmasked a_B / a_3). CONTROL = M72's committed phase-5 CONTROL children (val 12,644 pickups, 12 clears, 3 deaths). Validate the 3 ARM children on 96400–96403 with M72's val code | ARM pooled val pickups ≥ **14,541**; ARM val clears ≥ **11/12**; ARM pooled val deaths ≤ **9** | hard stop **10.0M** |
| 3 | Dev eval with M73's committed dev orchestrator: ARM + M72 CONTROL children + parents, Stage 1 Easy 16 dev 20k, meter on; parents reproduce M63 | final criteria | hard stop **2.0M** |

- **CP1 budget, written reason:** the brief's CP1 line is ≤ 2.5M; the pipeline projection is 2.25M (12 × 167,384 for
  T76 + ≤ 12 × 20,015 for v3-m3). The budget reserves 20,015 + the per-episode lookahead ceiling (**300,000**, 1.9× the
  pipeline's 155,850; reaching it fails that episode closed = infrastructure failure) for each in-flight T76 episode;
  with two concurrent episodes a 2.5M hard stop would refuse the 12th T76 episode unless the average T76 episode cost
  ≤ 186k. The hard stop is therefore **2.75M** (= 2.5M + one in-flight reservation's slack, 10 % over the line, within
  G6's 20 %); the expected spend stays ≈ 2.25M. M76 total stays ≤ 15M: checks 0.22M + CP1 ≤ 2.75M + CP2 ≤ 10M +
  CP3 ≤ 2M = 14.97M.
- **v4(T_B)** (report-only upper bound; `m65.play_v4` with T_B as the base planner): **not run at CP1** — its
  projected cost (≈ 12 × 60–80k, from M67's v4 Stage 1 demos) does not fit the ≈ 0.25–0.5M left under the CP1 hard stop
  after the 24 primary episodes; it may run report-only after CP3 if ≥ 1.0M of the 15M total remains (reason recorded).
- **CP2 labelling — written deviation from the brief's suggested implementation:** the brief suggests computing T76
  labels after each rollout chunk by `replay_to` + fork, with a one-phase lag allowed. M76 instead computes them
  **online in the phase process at each decision state** (the same place M73/M74 compute their aux labels:
  `m61.teacher_label` replaced), forking from the live state: no replay, no lag, the same labels by determinism (the
  checks show fork child = fresh replay on 20/20). Phase processes therefore run single-threaded (shim + 1 torch /
  BLAS thread); a second thread fails the fork closed. The brief's replay safeguard is kept as a post-hoc check: after
  CP2 training, ≥ 20 forked states sampled from the committed step logs (`random.Random(7601)`, ≥ 1 per lineage) are
  re-simulated in a fresh plain process (reset + replay of the logged moves with `digest_after` checked on every step,
  `oracle_lookahead.replay_to`) and their T76 label must equal the logged label; any mismatch invalidates CP2
  (INDETERMINATE, infra). Per-phase lookahead ceiling **600,000** (fail closed). If online labelling turns out
  infeasible (thread check fails), the fallback is the brief's own design (end-of-phase relabel by replay + fork, one-
  phase lag, recorded) under the same thresholds.
- **G7 2a session rule:** self-continue to the next checkpoint only on an unambiguous pass (every condition clears by
  > 2 % relative, or by ≥ 1 count for integer criteria; computed in `cp1.json` → `unambiguous_pass`).

**Final criteria (CP3; M74's verbatim):** ARM ΣP ≥ 1.25 × CONTROL ΣP and ≥ 1.25 × parents' ΣP and ARM > CONTROL on
≥ 2/3 lineages and ARM ΣC ≥ 46/48 and ΣD ≤ max(CONTROL ΣD + 5, 24), Bombs 0, fatal outward 0 → **SUPPORTED**;
ARM ΣP ≤ 1.05 × CONTROL ΣP or ΣC ≤ 43/48 → **FALSIFIED**; else **INDETERMINATE**. Incomplete → INDETERMINATE.

**Mechanism check (report only):** veto rate (a_B vetoed / a_B ≠ a_3), disagreement share (forks / decisions), y
profile and alive share above the line, pickups above / below the line, lost items; CP2: the student's y profile and
its agreement with T76 labels on gate-true states.

**Fallback (brief):** CP1 FAIL on pickups with the line reached (≥ 3 %) → next = v4(T_B) labels (full backtracking).
CP1 FAIL on alive share < 3 % → retire the T_B family for P2. CP2 FAIL with CP1 PASS → the anchor transfers survival
but not item seeking (report label agreement). Any CP miss / borderline / infra failure → stop, commit, wake the
supervisor.

**Budget:** M76 ≤ 15M decisions, ≤ 3 worker runs, by 2026-12-12 12:00 SGT; processes ≤ 2 h each (≤ 4 h job cap).

## CP1 result — FAIL (pickup condition); survival conditions PASS → M76 stopped per the preregistration

Preregistration **T-20261128-232** (commit 8610f1b6). CP1 run 12:26–12:52 SGT (26 min, 2 cores, 24 processes, all
rc 0; driver unchanged since the preregistration). `cp1/cp1.json`, report-only `cp1/mechanism.json`.

| Teacher (seeds 110000–110011, Stage 1 Easy 20k) | pickups | clears | deaths | alive share above y 160 | items lost | Bombs |
|---|---|---|---|---|---|---|
| v3-m3 | 11,302 | 12/12 | 2 | 0.0 % | 4,108 | 0 |
| **T76** | **13,809 (1.222×)** | **12/12** | **4** | **17.0 %** | **1,315** | 0 |

- pickups ≥ 1.30 × v3-m3 = 14,692.6 → **FAIL** (13,809; 1.222×);
- clears ≥ 11/12 → PASS (12); deaths ≤ v3-m3 + 4 = 6 → PASS (4); alive share above the line ≥ 3 % → PASS (17.0 %).
- G7 unambiguous rule: not applicable (CP1 failed) → **no CP2**; the session stops M76 and wakes the supervisor.

**Mechanism (report only):** the veto removes T_B's survival failure (M74 T_B on 103000–103011: 8/12 clears, 24
deaths; T76 here: 12/12, 4 deaths) while keeping the pull (17.0 % of alive time above the line; T_B 15.6 %). T_B ≠
v3-m3 on 28.0 % of decisions (38,514 forks); the oracle vetoed only **196 (0.51 %)** of them, i.e. a few well-placed
vetoes suffice. Items lost fell **−68 %** (4,108 → 1,315) and T76 picks up 91.3 % of the items it sees (v3-m3 73.3 %;
3,690 pickups above the line, 10,119 below). But the items available barely change (pickups + lost: v3-m3 15,410,
T76 15,124; T76 episodes are ~8 % shorter in alive frames, 11,456 vs 12,511 mean), so **the 1.30× threshold sits
near the ceiling**: T76 would need 97.1 % of its 15,124 items, and collecting every one would give 1.338×. The
pickup condition therefore tests near-perfect collection rather than reaching the line.

**Decisions:** CP1 **2,587,084** (24 episodes: T76 12 × 187–238k incl. 2,299,055 lookahead decisions; v3-m3 12 ×
12–13k) — 3.5 % above the 2.5M line, under the preregistered 2.75M hard stop. Checks 216,166. **M76 total 2,803,250**
of 15M; worker runs 1 of ≤ 3.

**Fallback (brief, preregistered):** CP1 FAIL on pickups with the line reached (≥ 3 %) → "the veto removes the pull
where it matters; next = v4(T_B) labels (full backtracking)". The mechanism above suggests a different reading for
the supervisor to weigh: the veto rarely fires (0.5 %) and does not remove the pull; the shortfall is the ratio
ceiling (≈ 1.34× of v3-m3's pickups is the maximum on these seeds). A label source that already collects 91 % of the
items and keeps 12/12 clears may be worth distilling (CP2) under a re-planned CP1 threshold — the supervisor decides
(G6: first miss).
