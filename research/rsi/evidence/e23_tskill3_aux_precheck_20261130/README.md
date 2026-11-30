# M41 / E23 — identity checks before the preregistration (2026-11-30, lane A)

Driver: `research/rsi/e23_tskill3_aux.py precheck` (brief 2026-11-30-e task M41, carried over by -f/-g).
Preparation only (brief -g): <= 0.05M decisions today; the native run is NOT before 00:00 SGT 2026-12-01.

All three checks required by the brief before preregistration PASS on 3/3 parents (`precheck.json`, `all_pass: true`):

1. **Save/load round trip** (`roundtrip_<p>.json`): the E8 child (546 inputs) loaded through the TSKILL3 switch is
   wrapped by `obs_tskill3.expand_input` (zero-init new columns), saved with the unchanged `torch_ppo.checkpoint`
   (`input_dim` 612; first-layer keys `base.0.old.weight`, `base.0.old.bias`, `base.0.w_new`) and reloaded by the
   unchanged `torch_ppo.load_policy` (class patched to build the expanded network for 612 inputs): state dicts
   identical, outputs (move logits, skill logits, value) `torch.equal` to the plain 546 network on 256 random
   states with random new columns, `w_new` all zero.
2. **Wrapped masked parent = committed masked parent evaluation on dev seed 42152** (`evalcheck_<p>.json`): the
   reloaded wrapped checkpoint, evaluated by E17/E22b's unchanged eval child (deterministic, wall mask on, skills
   NONE) with TSKILL3 features, reproduces E12's committed `parent_masked_<p>/eval_42152` trace: identical
   movement/skill actions and alive flags on every decision, alive frames 4510 / 4933 / 5544, report digest
   identical. 0 cache misses of the TSKILL3 feature switch.
3. **First warm-up rollout = committed E22b's** (`it0_<p>.json`, `it0_<p>.steps.jsonl.gz`): E22b's real training
   configuration (seed base 47000, E8 child init, v3-m3 aux labels) under the TSKILL3 switch, stopped after the first
   rollout's update: the 512 step-log rows (ep, k, move, skill, alive, invulnerable, deaths, post alive, digest)
   equal `e22b_v3m3_aux_20261130/v3m3_aux_<p>/steps.jsonl.gz` rows 0-511.

Decisions: 17,123 (eval 4,710 + 5,133 + 5,744; it0 3 x 512). Engineering smoke after the checks, not committed
(training seed 47900+ smoke train 2,048 with the PPO phase, aux CE on 612-feature buffer, checkpoint, mechanism block;
gate-v3 rollout of that smoke model on training seed 47600, 3,951; one gate-v3 label state, replay 3,951 + lookahead
2,280, policy reproduced on 3,951/3,951 replayed decisions, 1 thread): 12,230. Total preparation today 29,353 (cap 50,000).

Library sha256 2bc25609f0a7697517e6605d0286696308be3f41b89547e561474f9511d38798 (build_rebuilt_sim.sh + X11-less SDL3
taisei-3.4.12; apt gettext), nothreads shim a8e7beee..., torch 2.9.1+cu128 CPU, Python 3.13.
Logs: native stderr with the benign VFS / W: lines filtered (first 50 lines kept).
`python research/rsi/test_e23_tskill3_aux.py` re-derives `precheck.json` from the per-check files.
