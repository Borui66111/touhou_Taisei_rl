**Best verified learned policy as of 2026-12-12: HN-107 (experiment M110).** It plays by itself, with no shield, no Bomb rule and no simulator lookahead, and it chooses its own Bombs. These are the only kind of model that can run on the real game as it is.

**Primary file:** `hn107_lineage48600.pt`. The other two files are the same recipe trained from different seeds (lineages).

### Verified results (simulator, dev seeds 42152–42167, 20k-frame cap, all 3 lineages pooled)
| Setting | Clears | Mean frames |
|---|---|---|
| Stage 1 Easy | 48/48 | 20,000 |
| Stage 1 Normal | 42/48 | 18,476 |
| Stage 1 Hard | 26/48 | 14,719 |
| Stage 3 Easy | 9/48 | 13,991 |
| Stage 3 Normal | 2/48 | 9,715 |

Per lineage, mean frames on Stage 1 Hard / Stage 3 Normal / Stage 3 Easy:
- 48500: 15,993 / 8,272 / 13,261 (best on Stage 1 Hard);
- **48600: 14,593 / 11,840 / 16,101 (best overall; Stage 1 Normal 12/16);**
- 48700: 13,570 / 9,034 / 12,612.

### How it was run
- One action per frame (`frames_per_action` 1). Deterministic argmax on the movement head (18 actions) and the skill head (None / Bomb / Special).
- Wall mask on. The skill head is masked by remaining Bomb stock (`taisei_skill_mask_v2_respawn`).
- Reimu A. Trained on the rebuilt simulator (public Taisei 5668c41b plus a patch).

### Compatibility warning for the live Windows controller
This is a **TSKILL3** model with **612 inputs**. The current live controller (`rl_skill_v2`, `LIVE_POLICY_CONTRACT.md`) loads **TSKILL2** models with **546 inputs**, so it will not load this file as it is.

The live side needs two things:
1. the extra 66 observation features from `my_test/native_rl/obs_tskill3.py`;
2. an exporter for the 612-input network. Its first layer is stored as `base.0.old` (the 546 original columns) plus `base.0.w_new` (the new columns).

A follow-up release will add these.

### Loading in Python
`torch.load(path, map_location="cpu", weights_only=False)` returns a dict with these keys:
- `model`: the state_dict for `SkillActorCritic` in `my_test/native_rl/torch_ppo.py`;
- `input_dim`, `actions`, `width`, `policy_type`, `skills`, `skill_action_mask_version`;
- `config`: the EnvConfig used in training.

### Sources and checks
- Source commit `44fe26d`. Evidence: `research/rsi/evidence/m110_hn_bomb_20261212/`.
- SHA-256 values are in `SHA256SUMS`. The 48600 hash matches the training run's own manifest.
