# M80 (G6 LONG, lane B) — F0 fan-out runner + M78 on GitHub-hosted runners

Brief: `claude/taisei-rsi-worker-brief-20261209-c.md` task M80 (rank 2, supervisor Cycle 47). M78's design and
criteria: brief 2026-12-09-b §M78 verbatim (driver `research/rsi/m78_t76_student.py`; T76 =
`m76_safe_pickup_teacher.py` unchanged, sha256-pinned). New code: `research/rsi/m80_fanout.py` (wrapper; no core
module changed), `research/rsi/fanout/{plan.py,run_job.py}`, `.github/workflows/rsi-fanout.yml`, tests
`research/rsi/test_m80_fanout.py`.

## F0 — infrastructure

- **Trigger:** a push to `research/rsi-automation-v1` whose HEAD commit adds/changes exactly one job spec
  `research/rsi/fanout/jobs/<id>.json` (workflow_dispatch only fires from the default branch; main is never touched).
  `plan.py` validates the spec (allowlisted entry point and modes, ≤ 3 matrix jobs, timeout ≤ 330 min, argv list only —
  no shell, reserved native flags set by the runner).
- **Each job:** apt deps + SDL3 taisei-3.4.12 + `build_rebuilt_sim.sh` exactly as `rsi-rebuilt-sim.yml`,
  `validate_rebuilt_sim` must PASS, single-thread shim compiled from `oracle_nothreads.c`, `torch==2.9.1` from PyPI,
  the entry point via `run_job.py`, SHA256SUMS, artifact upload (7 days).
- **Deviation from the brief (disclosed):** the worker session cannot download artifacts — `gh api …/artifacts/<id>/zip`
  redirects to `productionresultssa*.blob.core.windows.net`, which this session's network proxy refuses
  ("no rule or network setting allows this host"; tested 2026-12-09 14:31 SGT). So each job also commits its outputs
  (files ≤ 50 MB, with SHA256SUMS) back to `research/rsi/fanout/results/<job_id>/<name>/` on the same branch with the
  automatic `GITHUB_TOKEN` (contents: write for that job only; no secrets; a GITHUB_TOKEN push triggers no workflow).
  The worker reads them with `git fetch` and re-checks every sha256.
- **Parallel T76 labelling** (`m80_fanout.install_async`): at a_B ≠ a_3 the phase process forks one continuation child
  (the same `oracle_lookahead.continuation` call as `fork_lookahead`) and keeps stepping; labels are written into the
  step-log row when reaped and every child is drained before each PPO-update hook and before the phase files are
  written. A child's outcome depends only on the state at the fork, so outputs equal the serial labeller.

### Local pre-check (this session, 2 cores; report-only, before the runner run)

- `f0/local_replay/replay.json`: M76 CP1 T76 episode 110000 replayed in a fresh plain process — 11,759 decisions,
  0 post-state mismatches, final digest 12133588629830909405 = committed report digest.
- `f0/local_smoke/`: M78 smoke A with the parallel labeller (2 label processes): step logs (incl. T76 labels), fork
  logs and train logs **identical** to M78 CP0's committed serial smoke A; forks_sha256 e17aa3a2… equal. The model
  file sha256 differs (0df2a260… vs e954f2fe…) only because torch_ppo checkpoints embed the library / resource path
  strings; path-independent tensor digest 2512f983…. Rate 812 decisions/s incl. lookahead (serial M78 smoke ≈ 415).

## F0 acceptance on runners — **FAIL on (c)** → M80 stopped before any M78 preregistration (brief: F0 FAIL → stop, wake the supervisor)

Summary: `f0/f0.json` (outputs under `research/rsi/fanout/results/f0-20261209/` and `…/f0b-20261209/`, every
SHA256SUMS re-checked OK).

- **(a) PASS** — `validate_rebuilt_sim` PASS in all 6 runner jobs (library b412cc68…, shim a8e7beee… = local).
- **(b) PASS** — M76 CP1 T76 episode 110000 replayed in a fresh runner process: 11,759 decisions, 0 post-state
  mismatches, final digest 12133588629830909405 = committed.
- **(c) FAIL as written** — attempt 1 (run 48246835466, default torch math): the two runner smokes have identical
  step logs (incl. T76 labels) and fork logs (forks_sha256 e17aa3a2… = M78's serial smoke) but different train logs
  and models (PPO update values differ at ~1e-7 from the first update). Attempt 2 (run 48251034345, CPU math pinned in
  `run_job.py`: ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41; three smokes, CPU recorded):
  the two **AMD** runners (EPYC 9V74, EPYC 7763) are identical on every item incl. model sha256 c3b8ff82…; the
  **Intel** runner (Xeon 6975P-C) differs from them (train logs / model) and equals this session's local Intel run
  with the same pinning (model state f2b8dee6…). So the fan-out is deterministic per CPU vendor, not across vendors
  (most likely MKL's vendor-specific GEMM paths); GitHub-hosted ubuntu-24.04 runners are a mix of both.
- **Rates / projection (report):** 1,206 (Intel) / 918 / 677 (AMD) decisions/s incl. lookahead on 4 cores → one M78
  lineage (7.12M at the CP0 fork share) ≈ 1.6–2.9 h + rebuild ≈ 7–8 min, within the brief's ≤ 5 h per-chain check.
- **Decisions:** local pre-check 191,503 (rebuild 150,000 + smoke 41,503) + pinned local smoke 41,503 + runners
  11,759 (replay) + 5 × 191,503 (rebuild + smoke) = **1,202,280** of M80's 26M (no M78 training seed played).
- Ready for a re-plan (committed, unused): per-runner `chain` mode (rebuild → phases 0–5 → val 96400–96403 →
  fresh-process label fidelity, 8.0M hard stop per runner), `cp1` collection with the brief -b CP1 rule, and a
  drafted job spec (not committed: a committed spec would launch it).

---

## M78 preregistration (whole task; brief 2026-12-09-d §M80, criteria = brief 2026-12-09-b §M78 verbatim) — written before any M78 training seed is played

Dispatched by the supervisor (Cycle 48, lane B). **F0′ replaces F0 (c)** (supervisor decision, brief 2026-12-09-d,
ledger T-20261128-244 — not a result of this task).

**Hypothesis H78 (brief -b, verbatim):** T76 (M76's committed teacher, byte-identical) collects 91 % of the items it
sees with Stage 1 Easy survival intact. Its labels on the student's own states, used as the aux anchor in the M72
CONTROL recipe, make the student lose fewer items and collect more without losing clears — the first learned P2
progress.

**Design (= M76 CP2 / brief -b, unchanged):** M72 CONTROL recipe (E28r parents 48500 / 48600 / 48700, Stage 1 Easy in all
6 phases, β 0, rollout seeds 85000+ / 100000+ / 101000+ as M72, torch seeds 100 p + j + 1,000,000, λ_aux 1, FIFO 200k
from the rebuilt M54 aggregate); the new states' aux labels from **T76** (`m76_safe_pickup_teacher.py` unchanged,
sha256-pinned through m78; `oracle_lookahead.fork_lookahead` semantics with `alive_drop`), computed by M80's parallel
labeller inside the phase process (one fork child per a_B ≠ a_3 decision, drained before every PPO-update hook and
before the phase files are written; identical to the serial labeller — F0 local check, forks_sha256 e17aa3a2…).
No label lag (labels are complete before every update). CONTROL = M72's committed phase-5 CONTROL children (val on
96400–96403: pickups 12,644, lost 4,427, clears 12, deaths 3). Lookahead decisions are charged.
Driver: `research/rsi/m78_t76_student.py` (unchanged since 064f9280) through `research/rsi/m80_fanout.py` (`chain` mode,
one lineage per GitHub-hosted runner job, job spec `research/rsi/fanout/jobs/m78-cp1-20261209.json` committed in a
separate commit after this preregistration is pushed).

**F0′ (written in, brief -d):** each fan-out job (i) records `/proc/cpuinfo` vendor and model name in its outputs
(`vendor_gate.json`, `chain_<p>.json`, `runner_job.json`); (ii) before any training runs M78 smoke A once
(`cmd_f0_smoke`, unchanged) and requires its path-independent model-state digest to equal the committed reference for
that vendor — GenuineIntel `f2b8dee6750b2a2487d6925f49bfca5af5a1bc561edf97a0e6f695691b80ceda` (local pinned smoke =
f0b-20261209/smoke-b1), AuthenticAMD `af8f5be65ca076e1c4ad3410e0fb8281e98747cf7c3110a26f1236db92b07623`
(f0b-20261209/smoke-b2 = smoke-b3); any other vendor or digest → `vendor_gate_fail`, the job stops (re-launching is
allowed); (iii) keeps the pinned math env of da6e4cbc (ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT,
ONEDNN_MAX_CPU_ISA=SSE41). A chain never resumes across vendors; if a job dies, the whole chain is rerun from its start
(new job spec). Reproducibility claims are "same vendor"; evaluation claims rest on the committed traces (sim replay,
vendor-independent). Outputs are committed back by the job (≤ 50 MB files + SHA256SUMS) and re-checked by sha256.

**CP1 (brief -b, verbatim):** train 3 ARM chains phases 0–5 → validate on 96400–96403 with M72's val code →
PASS iff ARM pooled val pickups ≥ **13,403** (1.06×); ARM pooled lost ≤ **3,763** (0.85×; 0.85 × 4,427 = 3,762.95, read
as ≤ 3,763); clears ≥ **11/12**; deaths ≤ **9**; Bombs 0, fatal outward 0. Infrastructure check (not a criterion of the
brief; failure makes CP1 INDETERMINATE, never PASS): 7 forked states per chain re-labelled in a fresh plain process
(`cp2-fresh`, digest-checked replay), all must match.
**CP2 (brief -b):** dev eval with M73's committed queued dev orchestrator (runners allowed): ARM + M72 CONTROL children +
parents, Stage 1 Easy 16 dev 20k, meter on; parents reproduce M63.
**Final criteria (brief -b, fixed then, verbatim):** SUPPORTED iff ARM ΣP ≥ **1.08 × CONTROL ΣP** and ≥ 1.08 × parents' ΣP,
ARM ΣP > CONTROL on ≥ 2/3 lineages, ARM Σlost ≤ **0.80 × CONTROL Σlost**, guard ΣC ≥ 46/48 and ΣD ≤ max(CONTROL ΣD + 5,
24), Bombs 0, fatal outward 0. FALSIFIED iff ARM ΣP ≤ 1.02 × CONTROL ΣP or ΣC ≤ 43/48. Else INDETERMINATE.
SUPPORTED → auditor DEEP (T76, `oracle_lookahead`, fan-out) before it counts.
**Mechanism (report):** student y profile and alive share above y 160; pickups above/below the line; agreement with T76
labels on gate-true states; label-lag share (0 by construction); veto rate on student states.
**Fallback (brief -b, verbatim):** CP1 FAIL with ARM lost ≤ 0.95 × CONTROL → anchor transfers a little; next = higher
λ_aux or T76-only buffer (not briefed). CP1 FAIL with no change in lost items → the anchor does not transfer item
seeking; retire label-only P2 distillation for this recipe. Collapse in clears → stop.
**Self-continuation (G7 2a):** CP2 only on an unambiguous CP1 pass (every condition clears by > 2 % relative, ≥ 1 count
for integer counts) and only within the remaining M80 budget; otherwise stop and wake the supervisor.

**Budget (written reason: M78 CP0 projection 21.35M at the CP0 fork share 66.0 % × 59.9 lookahead decisions per fork,
T-20261128-238; brief -c/-d: M80 ≤ 26M, CP1 ≤ 24M lookahead charged, CP2 ≤ 2.0M):** M80 so far 1,202,280 (F0) +
191,503-class local F0′ gate pipeline check. Per runner job: F0′ gate ≤ 215,000 (own budget file; charged to M80 F0′),
chain hard stop **7,985,000** (= (26M − 1,202,280 − 191,503 − 3 × 215,000) / 3, rounded down; 3 × 7,985,000 = 23,955,000
≤ 24M), so M80 stays ≤ 26M in the worst case. Each phase reserves its worst case (every decision forks the full 60)
capped by what the chain's hard stop leaves after a validation / fidelity tail of 4 × 20,015 + 7 × 20,061 = 220,487;
the cap is the phase process's lookahead ceiling (fail closed above it). Expected: 3 × (7.12M + rebuild 0.15M + val
0.08M + fidelity ≤ 0.14M) ≈ 22.5M; a chain whose mean fork share exceeds ≈ 0.74 stops on its hard stop (CP1 incomplete →
supervisor). CP2 (≤ 2.0M) needs budget left inside M80's 26M after CP1; if not, supervisor decision.
**Per-chain wall self-check (brief -c):** F0 rates 1,206 (Intel) / 918 / 677 (AMD) decisions/s incl. lookahead on 4-core
runners → 7.12M = 1.64 / 2.15 / 2.92 h + rebuild ≈ 0.13 h + gate ≤ 0.15 h + val / fidelity ≈ 0.3 h ≤ **3.5 h ≤ 5 h →
PASS**. Job timeout 330 min; the chain stops starting new phases after 5.2 h.
**Seeds:** rollout 85000+ (48500) / 100000+ (48600) / 101000+ (48700) as M72; validation 96400–96403; smoke / gate game
seeds from lane B's check block 113000–113999 (M78 CP0). No dev or sealed seed; lane A's 104000–109999 untouched.
**F0′ local pipeline check before this preregistration (`f0prime/local_gate/`):** `m80_fanout.vendor_gate` in this
session (GenuineIntel, Intel Xeon @ 2.30GHz, pinned math env): 48500 aux rebuild 150,000 + smoke A 41,503 → model-state
digest f2b8dee6… = the Intel reference → **gate PASS** (191,503 decisions, 8.1 min, 1,035 decisions/s on 2 cores). The
process had loaded the earlier gate hard stop 250,000 (shown in vendor_gate.json); the committed value is 215,000.

## M78 CP1 result (run under M80 on GitHub-hosted runners) — **FAIL (pickups, lost)** → stopped per the preregistration

Fan-out run 48264375301 (job spec `m78-cp1-20261209`, commit 64fd7951), outputs committed back by the jobs to
`research/rsi/fanout/results/m78-cp1-20261209/chain-<p>/` (34a88aa3, 29433190, 9a525882); every SHA256SUMS re-checked
(171 files each, 0 mismatches). `cp1/cp1.json` = `m80_fanout.py cp1 --results-dir research/rsi/fanout/results/m78-cp1-20261209`
(the collection mode was added after the runs: it only reads the committed outputs through a symlink view).

| chain | runner CPU (F0′ gate) | val pickups | lost | clears | deaths | decisions charged (chain) | wall |
|---|---|---|---|---|---|---|---|
| 48500 | AMD EPYC 9V74 — PASS (af8f5be6…) | 4,663 | 1,153 | 4 | 1 | 4,269,390 (rebuild in the gate) | 1.91 h |
| 48600 | Intel Xeon Platinum 8573C — PASS (f2b8dee6…) | 3,967 | 1,361 | 4 | 1 | 4,602,891 | 1.90 h |
| 48700 | AMD EPYC 7763 — PASS (af8f5be6…) | 4,086 | 1,647 | 4 | 5 | 4,643,280 | 2.66 h |
| **pooled** | | **12,716** (≥ 13,403? **no**) | **4,161** (≤ 3,763? **no**) | **12/12** (pass) | **7** (≤ 9, pass) | 13,515,561 | |

Bombs 0, fatal outward 0, difficulty [1] every step; label fidelity 7/7 per chain (fresh plain process, digest-checked).
Vs M72 CONTROL (12,644 / 4,427 / 12 / 3): pickups **1.006×**, lost **0.940×**, deaths +4.
**Preregistered fallback that applies:** CP1 FAIL with ARM lost ≤ 0.95 × CONTROL → the anchor transfers a little; next =
higher λ_aux or a T76-only buffer (not briefed). No collapse in clears. No CP2.
**Mechanism (report only):** T76 labels on the student's states: forks (a_B ≠ a_3) 210,011 of 526,848 decisions
(**39.9 %**, vs the CP0 smoke's 66 % on the parent's first 1,024 states), 59.4 lookahead decisions per fork, vetoes
0.84–1.03 % of forks; label lag 0 by construction. Per lineage pickups vs M72 CONTROL: 1.157× / 0.904× / 0.966×.
**Decisions:** CP1 chains 13,515,561 + F0′ gates 3 × 191,503 = 574,509 (all three vendor gates PASS) → M80 total
1,202,280 (F0) + 191,503 (local gate check) + 574,509 + 13,515,561 = **15,483,853** of 26M (CP1 line 24M held).
