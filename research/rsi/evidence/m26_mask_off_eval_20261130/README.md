# M26 — mask-OFF evaluation of mask-trained PPO (QA-7)

Brief `claude/taisei-rsi-worker-brief-20261130.md` task M26 (lane A). Preregistration **T-20261128-113**
(commit e878abd); result event **T-20261128-114**. Driver `research/rsi/m26_mask_off_eval.py`.

**Decision (preregistered rule): "mask training does not teach the wall".** Mean mask-off outward-command
rate FIXED (E16, W-1 fixed) **0.493** vs CONTROL (E14 shared, stale mask) **0.636**; the rule needed
FIXED ≤ 0.5 × CONTROL = 0.318.

| model | mask-off mean alive | mask-on (committed) | outward (mask off) | fatal outward deaths | gate v2 (mask off) | mask-on MI |
|---|---|---|---|---|---|---|
| E16 fixed_48800 | 1656.8 | 1401.4 | 0.440 | 7 | FAIL | 0.383 |
| E16 fixed_48900 | 2821.1 | 1982.2 | 0.408 | 7 | FAIL | 0.348 |
| E16 fixed_49000 | 1560.8 | 1973.0 | 0.630 | 8 | FAIL | 0.482 |
| E14 shared_48800 | 1621.5 | 1585.2 | 0.592 | 18 | FAIL | 0.512 |
| E14 shared_48900 | 2075.6 | 2012.9 | 0.522 | 7 | FAIL | 0.458 |
| E14 shared_49000 | 1881.2 | 2689.9 | 0.794 | 21 | FAIL | 0.334 |
| E17 aux_oracle_48500 (report only) | 6568.0 | 6974.2 | 0.002 | 0 | FAIL (unjustified stay) | 0.002* |
| E17 aux_oracle_48600 | 6259.1 | 5318.4 | 0.013 | 1 | FAIL (unjustified stay) | 0.007* |
| E17 aux_oracle_48700 | 6130.1 | 6256.0 | 0.002 | 0 | FAIL (unjustified stay) | 0.001* |
| E17 aux_teacher_48500 | 6112.6 | 6578.2 | 0.003 | 0 | FAIL (unjustified stay) | 0.004* |
| E17 aux_teacher_48600 | 4864.2 | 5258.6 | 0.005 | 0 | FAIL (unjustified stay) | 0.004* |
| E17 aux_teacher_48700 | 7080.8 | 6836.0 | 0.003 | 1 | FAIL (unjustified stay) | 0.002* |

Dev seeds 42152–42159, deterministic, skills NONE, wall mask OFF, 10k cap. Mask-on survival = committed
8-seed means; *E17 MI is over the committed 16 seeds. Outward = share of alive vulnerable decisions whose
command the wall mask (margin 12) would remove (gate v2 definition). All 96 episodes 3-death game overs
except one timeout (aux_teacher_48700 seed 42159); Bombs 0.

Pipeline check (before preregistration, `checks/`): one committed mask-ON episode per family (seed 42152)
reproduces the committed alive frames and the full movement-action sequence: 3/3 PASS.

Decisions: checks 12,075; core 102,536 (hard stop 0.3M); E17 add-on 305,661 (own cap 0.5M, written reason
in T-113); total 420,272. 96 + 3 jobs, all rc 0, longest 16.5 s. Library sha256 ed831e6b…
(validate_rebuilt_sim 6/6 PASS), torch 2.9.1+cu128 CPU.

Recompute: `python3 research/rsi/m26_mask_off_eval.py recompute research/rsi/evidence/m26_mask_off_eval_20261130`
(traces are compacted with `e12.compact_row`; `expand_row` restores everything the gate/audit read).
`*.stderr.txt` are native Taisei log lines (no-display warnings), kept for provenance.
