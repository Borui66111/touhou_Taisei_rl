# M24 / E13r — replicate of E13 (hindsight-oracle DAgger) on new training-seed blocks

Brief 2026-11-30 §M24 (= brief 2026-11-29-i §M24). Preregistration **T-20261128-119** (commit 12ca296); result event: the next ledger event citing M24.

**Verdicts (preregistered):** H24 replicate (M17 rules verbatim) **INDETERMINATE**; post-hoc-pooled 6 pairs **INDETERMINATE**.

| parent | CONTROL (16-seed mean) | ORACLE | rel | seeds better |
|---|---|---|---|---|
| 48500 | 5435.56 | 6321.88 | **+16.3%** | 10/16 |
| 48600 | 5151.06 | 5536.50 | +7.5% | 9/16 |
| 48700 | 6329.38 | 5044.88 | **−20.3%** | 5/16 |

- Replicate: mean rel +1.2% (> 0, so not FALSIFIED); SUPPORTED blocked by 48700 < −10% and the mechanism.
- Mechanism (M16 audit protocol, final 48600 students, seeds 47000–47003): student pre-hit oracle-fatal ORACLE 0.19 vs CONTROL 0.25 = −24% (needed ≥ 25%) → fail; fatal stays 5/19 vs 14/25; uniform 0.05 vs 0.00.
- Pooled with M17 (+7.3 / +17.9 / −10.9%): mean +2.96%, 4/6 improve, min −20.3% (< −15%) → INDETERMINATE.
- 48700 regresses under oracle labels in both M17 (−10.9%) and here (−20.3%); 48500 and 48600 improve in both.
- Bombs 0 (96 episodes); all game overs except 1 timeout (CONTROL-48500). Gate v2 FAIL 6/6 on unjustified stay (0.035–0.056, limit 0.02). Fatal outward-wall ORACLE 4 / 0 / 1, CONTROL 2 / 3 / 1.
- Relabelling ORACLE 48500 / 48600 / 48700: hits 48 / 39 / 41; relabelled 5,760 / 4,680 / 4,920; changed 960 / 696 / 593 (teacher dies within the hold 266 / 191 / 213, after 694 / 505 / 380); empty safe set 93 / 59 / 35; 0 dropped at the 3.2M cap.
- Training seeds 56500–56517 / 57600–57614 / 58700–58716 (seed_audit pass: no overlap with E8/E9/E13 blocks, dev, sealed or PPO seeds). CONTROL vs committed E9-ON (different seeds, report only): −8.7 / +6.1 / +3.8%.
- Decisions: ORACLE 3,061,939 / 2,794,643 / 2,640,512; CONTROL 345,015 / 595,501 / 356,963; fidelity 66,220 → run 9,860,793. Checks before prereg: G0 5,744, smoke 64,931 (not committed). 214 jobs, 0 failed, longest 2,388 s, run 20:33–21:52 UTC.

Files: `result.json`, `fidelity.json` + `fidelity/`, `g0/`, `jobs.json`, `logs/`, per candidate `model.pt` (not promoted), `train.jsonl`, `relabel/`, `aggregate_labels.npz`, `DATASET_CARD.json`, `card_sample/`, eval traces/reports/steps, `mech/` (48600 pair), `SHA256SUMS.prereg`, `SHA256SUMS`.
Recompute: `python3 research/rsi/e13r_replicate.py recompute research/rsi/evidence/e13r_replicate_20261130` (also `test_e13r_replicate.py`, needs numpy).
Library sha256 5e980b2c… (validate_rebuilt_sim 5/5), shim a8e7beee…, torch 2.9.1+cu128 CPU. Code: `e13_oracle_relabel.py` unchanged; `e13r_replicate.py` patches seeds, cap, names in-process.
