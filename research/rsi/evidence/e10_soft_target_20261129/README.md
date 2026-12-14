# E10 / M20 — soft-target DAgger (tau = 2.0) vs E8 hard-label DAgger

Preregistration: ledger T-20261128-103 (brief 2026-11-29-h M20 = brief 2026-11-29-c M9). Result: T-20261128-105.
Script: `research/rsi/e10_soft_target.py` (`recompute <this dir>` reproduces result.json and the 3 DATASET_CARD.json files).

- E7 parents 48500/48600/48700 -> 6 x 25k beta = 0 DAgger, E8 seeds/optimiser; only the movement loss changes:
  CE against q = softmax(teacher scores / 2.0). Control = committed E8 children (T-73), 8 dev seeds 42152-42159.
- Iteration 0 rollouts are identical to E8's on all 3 parents (single-factor check).
- **Verdict INDETERMINATE**: deltas -15.6% / +10.8% / +7.6% (mean +1.0%); E10-48700 high-regret 0.167 (E8 0.110,
  threshold 0.0933 -> mechanism fails in the wrong direction); fatal outward 0/2/3 (limit 1 per 8 seeds).
- Layout: `g0/` + `g0.json` pipeline check (E8 child-48700 seed 42152 = 5544, trace identical to T-73);
  `e10_of_<parent>/` model.pt (not promoted), train.jsonl, per-seed trace/report/steps (steps compacted outside
  48700 seeds 42152-42154; originals' sha256 in compaction.json), `steps/it*.steps.jsonl.gz` (training rollouts:
  move, digest, teacher label), `aggregate_labels.npz` (scores float32, teacher label, episode seed + step),
  `aggregate_full.json` (sha256/size of the float16-features aggregate: 79 MB for three > 60 MB, so not committed),
  `card_sample/` (oracle lookahead on 100 uniform states), `DATASET_CARD.json`.
