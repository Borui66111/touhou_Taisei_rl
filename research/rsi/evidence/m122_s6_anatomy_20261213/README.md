# M122 — Stage 6 death anatomy under fork2 (lane A; diagnosis on spent val logs)

Brief `claude/taisei-rsi-worker-brief-20261213-c.md` (supervisor Cycle 84; carries brief -b §2, T class ruled exactly).
Script `research/rsi/m122_s6_anatomy.py` (rules in its docstring), tests `research/rsi/test_m122_s6_anatomy.py`.

## 1. Declaration (committed before any sample life loss is classified)

`declaration.json`: script sha256, pins (m57 / m25 / tti_fork2 3e2597d1 / tti_fork_tele 93599bb2 / tti_shield_ext 4690b012 /
oracle_lookahead 558d2791 / tti_shield_bomb c3c14a5b / m118 / m119), constants, classes, preregistered reading, sample
plan (life losses from the committed traces), the report-sample T half, worst case.

- **Primary:** M119 CP1 ARM (`m119_f2_of_<p>`) S6E val 139100–139107 × 48500/48600/48700 — 24 episodes, **75 life losses**, T on every one.
- **Report only:** M120 CP1 ARM (`m120_tele_of_<p>`) S6E val 145100–145107 × 3 — 24 episodes, 74 life losses; T on a seeded random half (random.Random(122), 37 keys).
- **T** = M57 `best_of_safe` over M25 `continuation_policy` at j = k − 15 (K_HOLD 8, H 120, H_PREFIX 60, alive_drop), continuations {v3-m3 teacher, the M119 ARM full stack (LATE-107-COMBO + S30F on fork2 fd2_m0; Bomb channel forced 0)}; skill 0 everywhere.
- **Classes** (first match): B (Bomb active at k / enemy body / unidentified killer) → N (T not evaluable: M57 skip rule) → T → U (arm's active fork at k − 5 predicts no hit for the played action within 60 frames) → E-sel (shield overrode in k−5..k) → E-pass.
- **Reading (primary, shares of all S6 life losses):** T ≥ 40 % → "S6 needs earlier positioning"; E-sel ≥ 40 % → "shield escape selection"; U ≥ 30 % → "perception still blind"; else "mixed".
- **Budget:** declared worst case **1,494,880** decisions (≤ 1.5M; hard stop 2.0M). Full T on the report sample too would be 1,665,376 > 1.5M, so the brief's random-half fallback is applied to the report sample only (the primary keeps every life loss).

## 2. Plumbing smoke (outside both samples; `smoke/`)

M119 CP1 ARM **S5E** 48500/139005 and 48700/139005, first life loss only:
- Open-loop replay; the recomputed M119 ARM stack equals the committed shield row and executed action at **every** decision (1,143 + 1,140 decisions), pass.
- T search ran (safe sets 17 and 14; teacher and student witnesses).
- Fork-vs-fresh fidelity: 4 / 4 (2 teacher, 2 student) equal on digest_end, digest sequence, alive, death frame and frames.
- Cost: jobs 7,923 + fidelity 4,988 = 12,911 decisions.

Environment: libtaisei_sim sha256 cdb75982… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim PASS),
torch 2.9.1+cu128 CPU, Python 3, single-threaded children (oracle_nothreads shim).
