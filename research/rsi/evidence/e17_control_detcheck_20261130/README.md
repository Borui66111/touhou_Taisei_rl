# C0 — determinism check of the committed E17 AUX-TEACHER control (brief 2026-11-30-b)

Shared control check for M29 / M31 (done once, by lane B in M29). `e19_aux_only.py detcheck` re-trained the
committed E17 `aux_teacher_48500` (T-20261128-112) with the current code (torch_ppo with the opt-in
`policy_loss_coef`, default 1.0) via `e17_ppo_aux_oracle.py train --arm TEACHER --parent 48500`, as a full
run (140,832 decisions incl. the extended critic warm-up; more than the brief's minimum of warm-up + first
PPO phase), on training game seeds 47000+.

Result (`detcheck.json`):
- `train.jsonl`: **276/276 rows identical on every key** (copy of the new log here).
- `boundaries.json` identical (excluding `wall_s`); `buffer_labels.npz` and `steps.jsonl.gz` byte-identical.
- `model.pt`: file sha256 differs only through non-tensor metadata (`config.library_path` /
  `config.resource_path` of this build, and the M28 `EnvConfig` fields `stay_rule` / `stay_window_frames` /
  `stay_min_displacement_px` that did not exist when E17 ran); **all 42 tensors (model + optimizer state)
  are equal**.

So the control is the committed E17 AUX-TEACHER (16-seed means 6509.6875 / 5125.6875 / 6102.5625;
mean 5912.65). M31 can reuse this check.

Files: `detcheck.json` (second pass = comparison only, after the tensor-level check was added; the training
itself is from the first pass, whose stdout is `detcheck_stdout_first_pass.log`), `detcheck_train.log`
(native stderr of the training), `train.jsonl`. Library sha256 in `detcheck.json` provenance.
