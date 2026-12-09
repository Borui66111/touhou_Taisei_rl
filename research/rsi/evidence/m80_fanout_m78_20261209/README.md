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
