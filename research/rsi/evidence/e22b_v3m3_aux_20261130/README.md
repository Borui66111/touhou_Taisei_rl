# M40 / E22b — v3-m3 aux labels in the anchored PPO recipe (E17 AUX-TEACHER)

Brief 2026-11-30-d task M40, lane B. Preregistration T-20261128-142 (commit 8352058); driver `research/rsi/e22b_v3m3_aux.py`.

**Verdict: H40 SUPPORTED** (preregistered rule: mean paired change >= +5%, >= 2/3 improve, none < -10%, Bombs 0, mask-off outward <= 0.05).

| parent | E17 AUX-TEACHER (control) | E22b V3M3-AUX | change | seeds better | mask-off outward |
|---|---|---|---|---|---|
| 48500 | 6509.69 | 6492.50 | -0.3% | 7/16 | 0.0028 |
| 48600 | 5125.69 | 6456.44 | +26.0% | 12/16 | 0.0018 |
| 48700 | 6102.56 | 6405.81 | +5.0% | 10/16 | 0.0008 |

Mean change +10.2%; arm mean 6451.6 (control 5912.65). Bombs 0; fatal outward-wall 0; deaths 47/47/48, 0 clears, 1/1/0 10k timeouts.

Single-factor check (in-run): warm-up train.jsonl rows, warm-up step logs (episode, step, move, digest, flags) and the recorded E2 labels are identical to the committed control on 3/3 (40,448 / 20,480 / 20,480 warm-up decisions).

Report only:
- Final aux buffers: v3-m3 vs E2 label change 13.6 / 13.0 / 13.6%; stay share v3-m3 0.59 / 0.61 / 0.59 vs E2 0.54 / 0.56 / 0.54; QA-12 collapsed (17-action) near-tie share gap<0.01 = 0.8-0.9%.
- Gate v2 FAIL 3/3 (unjustified stay 0.077 / 0.078 / 0.072 vs control 0.056 / 0.047 / 0.043, plus stay excess > 0.2 vs the E2 shadow). The v2 flag is disagreement with E2 (M33), and the students now follow v3-m3.
- Gate v3 (M39 definition, 20 stays per cell on 47600-47603, M25_BESTOF_H120): U3 0.0008 / 0.0055 / 0.0027 vs M39 U3_ref 0.0037 (limit 0.0074) → proposed rule PASS 3/3 (the control's committed U3 was 0.0037 / 0.0211 / 0.0065). Not decision-grade: elsewhere cells 0/20 fatal, so their Wilson bounds dominate. Pre-hit sampled stays fatal-while-safe 1/40, 7/40, 5/40.
- QA-9 telemetry: PPO-phase clip factor mean 0.104 / 0.102 / 0.103, binding on 100% of minibatches.
- Critic EV last-10: -0.75 on 48500 (the warm-up-extended parent, as in E19/E20), 0.38 / 0.51 on the others.
- Cards (100 uniform buffer states, M16 oracle H=60): v3-m3 label oracle-fatal 0.00 / 0.02 / 0.00; E2 label on the same states 0.01 / 0.02 / 0.02.

Decisions: 719,404 / 694,592 / 697,209 per candidate (hard stop 800k), total 2,111,205 + 18,222 engineering before the preregistration.

Recompute: `python3 research/rsi/e22b_v3m3_aux.py recompute research/rsi/evidence/e22b_v3m3_aux_20261130` → result + cards reproduced, 0 manifest mismatches.
Models (`*/model.pt`) are not promoted.
