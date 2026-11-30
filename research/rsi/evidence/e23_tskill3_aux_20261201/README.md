# M41 / E23 — TSKILL3 v1 inputs in the E22b anchored-PPO recipe

Brief 2026-11-30-e task M41 (carried over unchanged by briefs -f, -g and -h), lane A. Preregistration T-20261128-154 (commit 4d1b597); driver `research/rsi/e23_tskill3_aux.py` (unchanged since the preregistration). Native run launched 2026-12-01 00:03 SGT (16:03:24Z), after the brief's "not before 00:00 SGT 2026-12-01"; finished ≈ 01:09 SGT.

**Verdict: H41 SUPPORTED** (preregistered rule: mean paired change vs committed E22b >= +5%, >= 2/3 improve, none < -10%, Bombs 0, mask-off outward <= 0.05 for every candidate).

| parent | E22b (control, 546 inputs) | E23 (TSKILL3 v1, 612 inputs) | change | seeds better | deaths / 16 eps | 10k timeouts | mask-off outward |
|---|---|---|---|---|---|---|---|
| 48500 | 6492.50 | 9882.63 | +52.2% | 16/16 | 16 | 15 | 0.0023 |
| 48600 | 6456.44 | 9805.31 | +51.9% | 16/16 | 21 | 14 | 0.0039 |
| 48700 | 6405.81 | 9929.69 | +55.0% | 16/16 | 16 | 16 | 0.0015 |

Mean change **+53.0%**; arm mean 9872.5 (E22b 6451.6). The 10,000-frame evaluation cap binds: 45 of 48 episodes reach it alive (0 stage clears; Stage 1 is ~12.5k frames), so these means are censored and the true effect is larger than measured. Bombs 0; fatal outward-wall 0 (mask on). Beyond the E2 teacher (per seed) 15 / 16 / 16 of 16.

Single-factor checks (in-run, all PASS 3/3): the critic-only warm-up train.jsonl rows and the warm-up step logs (episode, step, move, skill, flags, digest, v3-m3 label) equal committed E22b's (79 / 40 / 40 rows; 40,448 / 20,480 / 20,480 decisions), and the warm-up rows + E2 labels equal E17's. Pre-preregistration identity checks (save/load, wrapped parent eval = E12, first rollout = E22b) are in `../e23_tskill3_aux_precheck_20261130/`.

Report only:
- Mechanism: the new 66 columns are small but used — ||W_new||_F 2.63 / 2.33 / 2.51 vs ||W_old||_F 54.9 / 53.3 / 53.9; first-layer pre-activation variance share of the new columns ≈ 0.2%; grad×input saliency share on 1,000 pre-hit buffer states: TTI 1.5 / 1.1 / 1.3%, items 1.0 / 0.8 / 1.0%, walls 0.7 / 0.6 / 0.8%, base 546 ≈ 97%. Largest column norms in the TTI block. The behaviour change is therefore carried by a small input-weight change at decision margins; no claim is made about which TSKILL3 block is responsible (no ablation).
- Pre-hit stay share (≤ 120 decisions before a hit, eval traces): 0.41 / 0.43 / 0.60 vs E22b 0.61 / 0.62 / 0.65; elsewhere 0.73 / 0.65 / 0.70.
- Gate v2 (E2 shadow) FAIL 3/3 on unjustified stay 0.071 / 0.067 / 0.075 (+ stay excess 0.23 / 0.18 (passes) / 0.21); jitter 0.029 / 0.054 / 0.037 passes. The v2 flag measures disagreement with E2 (M33); report only.
- Gate v3 (M39 definition, 47600–47603, M25_BESTOF_H120, budget-capped samples): U3 0.0014 / 0.0012 / 0.0007 vs U3_ref 0.0037 (limit 0.0074) → proposed rule PASS 3/3; not decision-grade (elsewhere cells 0/20 fatal, Wilson-quadrature upper bounds ≈ 0.10). Pre-hit sampled stays fatal-while-safe 3/23, 4/36, 3/40.
- QA-9 telemetry: PPO-phase clip factor mean 0.093 / 0.091 / 0.091, binding on 100% of minibatches (E22b 0.104 / 0.102 / 0.103).
- Critic EV last-10 0.31 / 0.53 / 0.48; KL to parent last / max 1.85 / 3.44, 0.40 / 2.11, 1.24 / 3.41.
- Mask-off (42152–42159): mean alive 9920.1 / 9812.5 / 9929.0; fatal outward-command decisions 1 / 0 / 0.
- Cards (100 uniform buffer states, oracle H = 60): v3-m3 final-label oracle-fatal 0.01 / 0.03 / 0.01; E2 label on the same states 0.01 / 0.03 / 0.02. QA-12 collapsed near-tie field present.

Decisions: 797,277 / 796,675 / 796,540 per candidate (hard stop 800k; the card sample and gate-v3 sizes are budget-gated last on actual spend, as in E22b), total 2,390,492. 142 jobs, 0 failed; longest job 865 s (training 48500). Pre-preregistration spend (2026-11-30) 29,353, disclosed in T-154. Library sha256 70ced17a… (validate_rebuilt_sim on 2026-12-01 00:01 SGT: smoke, determinism, demo_replay, teacher_e4, teacher_e2 PASS; replay_roundtrip not run, no game exe), shim a8e7beee…, torch 2.9.1+cu128 CPU.

Limits named before the run: QA-13 (laser TTI radius; Stage 1 Easy has no lasers) and M48 (Stage 1 NEGLIGIBLE velocity-export inconsistency).

Recompute: `python3 research/rsi/e23_tskill3_aux.py recompute research/rsi/evidence/e23_tskill3_aux_20261201` → result + cards reproduced, 0 manifest mismatches.
Models (`*/model.pt`) are not promoted.
