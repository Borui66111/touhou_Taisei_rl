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

## 3. Result (run 16:14–18:50 SGT, local 2 cores, 48 / 48 episodes rc 0, 0 skipped)

Every primary decision passed the stack identity check (466,024 decisions: the recomputed M119 ARM stack equals the committed
shield row and executed action). Every report episode passed the tele_r6 row check. `result.json`, `per_life_loss.jsonl.gz`,
`primary/`, `report/`, `jobs.json`; `python3 research/rsi/m122_s6_anatomy.py recompute` → result_reproduced true.

**Primary: M119 CP1 ARM (fork2 fd2_m0) S6 Easy, 75 life losses**

| class | n | share | Wilson 95 % |
|---|---|---|---|
| B (Bomb active / enemy body / unidentified killer) | 12 | 16.0 % | 9.4–25.9 % |
| N (T not evaluable: k − 15 before the previous respawn end) | 1 | 1.3 % | |
| **T (trapped at k − 15)** | **0** | **0.0 %** | 0–4.9 % |
| **U (fork2 predicts no hit for the played action at k − 5)** | **42** | **56.0 %** | 44.8–66.7 % |
| E-sel (seen, shield overrode in k−5..k, still hit) | 18 | 24.0 % | 15.8–34.8 % |
| E-pass (seen, no override) | 2 | 2.7 % | |

**Preregistered reading: U ≥ 30 % → "perception still blind"** (the only rule that holds; T 0 % < 40 %, E-sel 24 % < 40 %).

- **No S6 death is trapped.** The best-of search found a safe move 15 decisions before every evaluable death; the median safe set is 12 of 18 moves (minimum 1). Safe-move witnesses: teacher 511, student 253. The arm's own move at k − 15 was already in the safe set for only 26 of 74.
- **The killers fork2 does not see (U, 42):** lasers 25, linear bullets 10, nonlinear bullets 7.
  - Lasers are the largest S6 killer under fork2: 30 of 75 deaths, against 23 / 77 S6 class-A lasers in M118's v1 sample.
  - Several U bullet killers only graze: contact metric 0.21–0.31 against the 0.25 contact line.
- The arm's fork predicts the death at k − 5 (t ≤ d + 2) for only 2 / 75. The exact played-path fork does so for 9 / 75.
- **The shield overrode in k − 5..k for 54 / 75 deaths** (fallback 14 / 75). It is reacting, but to hazards other than the killer.
- **NOCLEAR killers 11 / 75 (14.7 %)**, all 11 in boss phase 9 (the final spell; 18 deaths there). Boss phases at death: no boss 26, phase 9 18, phase 8 11, phase 4 8, others ≤ 3.
- **Per lineage (U / E-sel / B):** 48500 18 / 4 / 3; 48600 13 / 9 / 1; 48700 11 / 5 / 8.
- Class by killer type: E-sel = lasers 5, linear bullets 8, nonlinear 5; B = enemy body 8, unidentified 4.
- T Bomb report: no T deaths, so there is nothing to report on stock or active Bombs at k − 15.
- With U ranked before T (report): U 43, E-sel 18, B 12, E-pass 2 (same picture).

**Report sample: M120 CP1 ARM (tele_r6) S6E, 74 life losses; classes on the seeded T half (37)**

- B 8, N 6, **T 0**, **U 20 (54 %)**, E-sel 3, E-pass 0. The same reading would hold.
- NOCLEAR killers 32 / 74 (43 %); 30 of them are in boss phase 9 (33 deaths there).
- Laser killers 6 / 74: the telegraph fork removes most laser deaths, but the final-spell NOCLEAR bullets remain.
- View ignoring T (all 74): B 14, U 51, seen + override 8, seen + no override 1.

**Decisions:** primary 466,024 replay + 228,905 continuation frames; report 496,219 + 101,145; smoke 7,923 + fidelity 4,988
→ **1,305,204** ≤ 1.5M (declared worst case 1,494,880).

**Interpretation (diagnosis, no SUPPORTED / FALSIFIED claim).**

- Under fork2, S6 deaths are not dodge-room limited: an escape existed 15 frames earlier every time.
- They are mostly hazards the active fork still does not predict for the played action 5 frames out. Lasers come first; then bullets the fork misses by a graze margin, and nonlinear bullets.
- The two forks are complementary:
  - fork2 alone dies mainly to lasers (30 / 75);
  - tele_r6 alone dies mainly to final-spell NOCLEAR bullets (32 / 74, 30 of them in phase 9).
- This is the lane-B M121 question (combined fork). Perception is the lever, not a longer escape search.
