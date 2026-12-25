#!/usr/bin/env python3
"""F0 fan-out planner (M80, brief 2026-12-09-c): validate the ONE job spec added or changed by the pushed HEAD commit
under research/rsi/fanout/jobs/*.json and print the GitHub Actions outputs (matrix, spec path, timeout).

Spec schema (all keys required unless noted):
  {"job_id": "<[a-z0-9-]{3,60}>", "entry": "<one of ALLOWED_ENTRIES>", "timeout_minutes": <1..330>,
   "label_procs": <optional int 1..8>,
   "matrix": [{"name": "<[a-z0-9-]{1,40}>", "args": ["<mode>", "--flag", "value", ...]}, ...]   # 1..3 entries
  }
Args are passed as an argv list (never through a shell); the runner adds --library / --resource-path /
--nothreads-shim / --out-dir / --work-dir / --nproc itself, so a spec may not set them.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
JOBS = 'research/rsi/fanout/jobs/'
ALLOWED_ENTRIES = {'research/rsi/m80_fanout.py', 'research/rsi/m75_fanout.py',   # m75: M75 CP3 (lane A, run 2)
                   'research/rsi/m83_hit_predictor.py',                          # m83: M83 labels (lane B)
                   'research/rsi/m81_tti_shield.py',                             # m81: M81 CP3 episodes (lane B)
                   'research/rsi/m86_shield_v13.py',                             # m86: M86 CP1 / CP2 episodes (lane B)
                   'research/rsi/m87_shield_distill.py',                         # m87: M87 CP1 chains / CP2 dev episodes (lane B)
                   'research/rsi/m85_combo_shield.py',                           # m85: M85 CP1 / CP2 episodes (lane A)
                   'research/rsi/m90_scale_distill.py',                          # m90: M90 training chains / CP2 dev (lane B)
                   'research/rsi/m91_hard_curriculum.py',                        # m91: M91 train / dev jobs (lane A)
                   'research/rsi/m92_long_s3.py',                                # m92: M92 CP1 / CP2 jobs (lane B)
                   'research/rsi/m93_shield_sweep.py',                           # m93: M93 CP1 / CP2 episodes (lane A)
                   'research/rsi/m96_combo_base.py',                             # m96: M96 CP1 / CP2 episodes (lane B)
                   'research/rsi/m94_s30f_confirm.py',                           # m94: M94 S30F vs S30 episodes (lane A)
                   'research/rsi/m97_s3_clear_confirm.py',                       # m97: M97 S3 clear confirmation (lane B)
                   'research/rsi/m98_shield_bomb.py',                            # m98: M98 shield-triggered Bomb episodes (lane A)
                   'research/rsi/m101_s3_normal_probe.py',                       # m101: M101 S3 Normal probe CP1 / CP2 (lane B)
                   'research/rsi/m100_s3_bomb.py',                               # m100: M100 S3 Easy Bomb episodes (lane B)
                   'research/rsi/m102_s3_normal_bomb.py',                        # m102: M102 S3 Normal Bomb CP1 / CP2 (lane B)
                   'research/rsi/m104_s56_easy_bomb.py'}                         # m104: M104 S5 + S6 Easy Bomb CP1 / CP2 (lane B)
ALLOWED_MODES = {'f0-replay', 'f0-smoke', 'chain', 'm75-train', 'm75-eval', 'm83-rollouts', 'm83-labels', 'm81-cp3',
                 'm86-cp1', 'm86-cp2', 'm87-cp1', 'm87-cp2', 'm85-cp1', 'm85-cp2',
                 'm90-train', 'm90-cp2', 'm91-train', 'm91-dev', 'm92-cp1', 'm92-cp2', 'm93-cp1', 'm93-cp2', 'm96-cp1', 'm96-cp2',
                 'm94-run', 'm97-run', 'm98-run', 'm101-cp1', 'm101-cp2', 'm100-run',
                 'm102-cp1', 'm102-cp2', 'm104-cp1', 'm104-cp2'}
RESERVED = {'--library', '--resource-path', '--nothreads-shim', '--out-dir', '--work-dir', '--nproc'}
MAX_JOBS, MAX_TIMEOUT = 3, 330
ALLOWED_ENTRIES |= {'research/rsi/m103_new_stages_bomb.py'}                     # m103: M103 Stage 2 / 4 Easy probe (lane A)
ALLOWED_MODES |= {'m103-cp1', 'm103-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m105_s56_cap30.py'}                          # m105: M105 S5 + S6 Easy 30k cap (lane B)
ALLOWED_MODES |= {'m105-cp1', 'm105-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m107_s24_normal_bomb.py'}                    # m107: M107 S2 + S4 Normal probe (lane B)
ALLOWED_MODES |= {'m107-cp1', 'm107-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m106_learned_bomb.py'}                       # m106: M106 learned Bomb CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m106-cp1', 'm106-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m109_stage_exposure.py'}                     # m109: M109 Stage 5/6 exposure CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m109-cp1', 'm109-ctrl', 'm109-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m111_late_exposure.py'}                     # m111: M111 late-stage exposure v2 CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m111-cp1', 'm111-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m112_b89_combo.py'}                         # m112: M112 ARM-B-89 as BOMB-stack base (lane B)
ALLOWED_MODES |= {'m112-cp1', 'm112-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m110_hn_bomb.py'}                          # m110: M110 learned Bomb on Hard/Normal + scale CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m110-cp1', 'm110-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m113_b89_frontier.py'}                      # m113: M113 B89 BOMB base on S1 Lunatic + S4 Normal (lane B)
ALLOWED_MODES |= {'m113-cp1', 'm113-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m115_late_combo.py'}                        # m115: M115 LATE-107 vs B89 BOMB base on S5/S6 Easy + S3 Normal (lane B)
ALLOWED_MODES |= {'m115-cp1', 'm115-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m116_hn_combo.py'}                          # m116: M116 HN-107 vs B89 BOMB base on S3 Normal + S3 Hard (lane B)
ALLOWED_MODES |= {'m116-cp1', 'm116-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m114_mix_curriculum.py'}                     # m114: M114 merged curriculum on HN-107 CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m114-cp1', 'm114-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m117_s3h_confirm.py'}                      # m117: M117 S3 Hard dev confirmation, B89-COMBO + LATE report (lane B)
ALLOWED_MODES |= {'m117-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m119_kinematic_fork.py'}                   # m119: M119 kinematic fork v2 in the S30F shield, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m119-cp1', 'm119-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m120_laser_telegraph.py'}                  # m120: M120 laser telegraphs as fork hazards in the S30F shield, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m120-cp1', 'm120-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m121_combined_fork.py'}                   # m121: M121 combined fork (fork2 fd2_m0 + tele_r6) in the S30F shield, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m121-cp1', 'm121-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m123_comb_frontier.py'}                   # m123: M123 combined fork in the B89-COMBO stack on S1L / S4N / S3H, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m123-cp1', 'm123-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m126_bomb_decouple.py'}                   # m126: M126 Bomb-rule decoupling (rule on fork2 fields, move on comb) on LATE-107-COMBO, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m126-cp1', 'm126-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m125_bomb_decouple.py'}                   # m125: M125 Bomb-rule decoupling (comb shield, v1 rule trigger) in the B89-COMBO stack, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m125-cp1', 'm125-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m130_poc_layer.py'}                       # m130: M130 shield-gated POC pickup layer on the M81 S1 Easy stack, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m130-cp1', 'm130-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m129_laser_motion.py'}                   # m129: M129 laser-motion hazards (FD on collision-active lasers) in the combined fork on LATE-107-COMBO, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m129-cp1', 'm129-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m134_scoped_lasermo.py'}               # m134: M134 stage-scoped (S5/S6) moving-laser hazards in the combined fork on LATE-107-COMBO, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m134-cp1', 'm134-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m132_old_rows.py'}                        # m132: M132 frontier S5/S6 stack (M121 ARM) vs the M75-107 BOMB stack on S3E / S2N / S4E, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m132-cp1', 'm132-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m133_intercept_layer.py'}                 # m133: M133 lower-band horizontal intercept layer on the M81 S1 Easy stack, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m133-cp1', 'm133-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m136_new_rows.py'}                        # m136: M136 first capabilities on never-evaluated rows S2H / S4H / S5N + S1H dev row, K1 B89-COMBO vs K2 M121 ARM, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m136-cp1', 'm136-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m137_frontier_b89_rows.py'}                 # m137: M137 frontier stack (M121 ARM) vs B89-COMBO on S1L / S4N / S3H, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m137-cp1', 'm137-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m138_lunatic_rows.py'}                    # m138: M138 Lunatic rows S2L / S4L / S3L, K1 B89-COMBO vs K2 M121 ARM, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m138-cp1', 'm138-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m140_fresh_frontier.py'}                  # m140: M140 fresh-seed check of the S4N / S3H frontier rows, K1 B89-COMBO vs K2 M121 ARM, CP1 = final (lane B)
ALLOWED_MODES |= {'m140-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m139_hard_exposure.py', 'research/rsi/m139_hard_eval.py'}   # m139: M139 Hard exposure for LATE-107: step 0, training, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m139-checks', 'm139-train', 'm139-eval-checks', 'm139-cp1', 'm139-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m141_lineage_ensemble.py'}                 # m141: M141 lineage-averaged agent in the M121 ARM stack on S3H / S4H, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m141-cp1', 'm141-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m142_lunatic_fresh.py'}                    # m142: M142 fresh-seed check of the M138 Lunatic rows, CP1 = final (lane B)
ALLOWED_MODES |= {'m142-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m144_frontier_map.py'}                     # m144: M144 LATEH-125 in the M121 ARM stack vs the holders of the hard rows, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m144-cp1', 'm144-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m143_long_caps.py', 'research/rsi/m143_long_eval.py'}       # m143: M143 longer training episodes on Stages 4-6 (SHORT vs LONG caps from LATEH-125): step 0, training, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m143-checks', 'm143-train', 'm143-eval-checks', 'm143-cp1', 'm143-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m145_short_fresh.py'}                      # m145: M145 SHORT-143 vs LATEH-125 in the M121 ARM stack on the M144 CP1 seeds, CP1 = final (lane A)
ALLOWED_MODES |= {'m145-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m146_broad_exposure.py', 'research/rsi/m146_broad_eval.py'}   # m146: M146 new phase types (S3L / S5N / S2L / S4L / S2H) from LATEH-125: step 0, training, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m146-checks', 'm146-train', 'm146-cp1', 'm146-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m147_nofork.py'}                          # m147: M147 LATEH-125 without the comb fork on S2L / S4L / S2H, CP1 = final (lane B)
ALLOWED_MODES |= {'m147-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m149_long_scale.py', 'research/rsi/m149_scale_eval.py'}       # m149: M149 72 more phases from SHORT-143 on a merged schedule: step 0, training segments, CP1 (lane A)
ALLOWED_MODES |= {'m149-checks', 'm149-eval-checks', 'm149-train', 'm149-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m149_cp2_eval.py'}                       # m149 CP2 = final; opened only by the supervisor (lane A)
ALLOWED_MODES |= {'m149-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m148_fork_switch.py'}                     # m148: M148 SHORT-143 with and without the comb fork on Stages 2 / 3 / 4, CP1 = final (lane A)
ALLOWED_MODES |= {'m148-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m150_death_bomb.py'}                     # m150: M150 death-bomb rule on SHORT-143 in the M121 ARM stack, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m150-cp1', 'm150-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m151_first_clears.py'}                   # m151: M151 first clears on S5H / S6N / S5L / S6H in the DB stack, CP1 = final, opened by M150 CP1 (lane B)
ALLOWED_MODES |= {'m151-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m152_hold_bombs.py'}                     # m152: M152 hold back proactive Bombs in the DB stack (HOLD1 / DBONLY), CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m152-cp1', 'm152-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m155_swept_contact.py'}                  # m155: M155 the game's own contact test (swept segment, bodies) in the shield, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m155-cp1', 'm155-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m156_life5.py'}                          # m156: M156 take the free Stage 5 life (rule LIFE5 on the DB stack), one test (lane A)
ALLOWED_MODES |= {'m156-gate', 'm156-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m153_teach_deathbomb.py', 'research/rsi/m153_learned_eval.py'}   # m153: M153 death-bomb rule in the training rollouts (DBT vs SCALE-179), learned-only CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m153-checks', 'm153-train', 'm153-cp1', 'm153-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m153_stack_eval.py'}                      # m153 CP2 secondary: DBT-179 in M150's DB stack; opens with M153 CP2 (lane B)
ALLOWED_MODES |= {'m153-stack'}
ALLOWED_ENTRIES |= {'research/rsi/m157_swept_inputs.py', 'research/rsi/m157_swept_eval.py'}      # m157: M157 swept contact test in the policy's 18 time-to-impact inputs (SWT v SCALE-179; ZERO), learned-only CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m157-checks', 'm157-train', 'm157-cp1', 'm157-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m163_teach_both.py', 'research/rsi/m163_both_eval.py'}        # m163: M163 death-bomb rollouts + swept inputs in one policy (DBT-179 -> DBS-215), learned-only CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m163-checks', 'm163-train', 'm163-cp1', 'm163-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m158_hold_life5.py'}                    # m158: M158 HOLD1 on top of LIFE5 on Stage 5 (S5H, S5L, guard S5N), one test (lane A)
ALLOWED_MODES |= {'m158-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m160_moving_lasers.py'}                  # m160: M160 moving lasers in the shield on top of SWEPT+BODY, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m160-cp1', 'm160-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m161_one_credit.py'}                     # m161: M161 the whole game on one credit (separate library, built by the entry point), one test (lane A)
ALLOWED_MODES |= {'m161-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m159_cap_check.py'}                       # m159 step 0 (a): committed Stage 6 episodes continued to 40k frames (lane B)
ALLOWED_MODES |= {'m159-cap'}
ALLOWED_ENTRIES |= {'research/rsi/m159_stage6_life.py'}                     # m159: the standard stack alone on Stage 6 at 40k (map); the paired AIM test stays closed (lane B)
ALLOWED_MODES |= {'m159-map', 'm159-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m162_aim_stage6.py'}                     # m162: AIM over the whole of Stage 6 against M159's map, one test (lane B)
ALLOWED_MODES |= {'m162-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m164_plan_shield.py'}                    # m164: one-turn plans in the shield's fallback on top of SWEPT+BODY, CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m164-cp1', 'm164-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m166_full_lasers.py'}                    # m166: moving lasers on the complete stack, Stage 6 at 40k (lane B)
ALLOWED_MODES |= {'m166-main', 'm166-side', 'm166-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m167_hard_one_credit.py'}                # m167: the whole game on one credit on Hard / Lunatic, final stack (lane A)
ALLOWED_MODES |= {'m167-step0', 'm167-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/vid8_whole_game_video.py'}               # vid8: render one stage of the milestone film from the committed replay file (lane A)
ALLOWED_MODES |= {'vid8-render'}
ALLOWED_ENTRIES |= {'research/rsi/sealed5_dev.py'}                          # DEV side of SEALED-5: dev seeds 42152-42167 only, report only (lane A)
ALLOWED_MODES |= {'sealed5-dev'}
ALLOWED_ENTRIES |= {'research/rsi/m165_own_moves.py', 'research/rsi/m165_own_eval.py'}          # m165: M165 the rollouts execute the policy's own move, the shield only labels (DBT-179 -> OWN-215 v M163's DBS-215), learned-only CP1 / CP2 (lane B)
ALLOWED_MODES |= {'m165-checks', 'm165-train', 'm165-cp1', 'm165-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/m168_safe_set.py', 'research/rsi/m168_safe_eval.py'}          # m168: M165's recipe + a loss on the set of safe moves (SAFE-215 v OWN-215), learned-only CP1 (lane B)
ALLOWED_MODES |= {'m168-checks', 'm168-train', 'm168-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m169_safe_eval.py', 'research/rsi/m169_safe_train.py'}   # m169: M169 refits of OWN-215 with the safe-set loss + skip layer v CE, SAFE-215 training, learned-only CP1 / CP2 / CP3 (lane B)
ALLOWED_MODES |= {'m169-cp1', 'm169-cp2', 'm169-cp3', 'm169-checks', 'm169-train'}
ALLOWED_ENTRIES |= {'research/rsi/m170_own_stack.py'}                      # m170: M170 OWN-215 v SHORT-143 as the base of FULL + LASER on S6H / S6L (lane B)
ALLOWED_MODES |= {'m170-main', 'm170-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m173_stack_base.py'}                     # m173: M173 SHORT-143 v OWN-215 v SAFE-215 as the base of FULL + LASER, fresh seeds (lane B)
ALLOWED_MODES |= {'m173-main', 'm173-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m171_fresh_refit.py'}                   # m171: M171 SAFE+SKIP refit v OWN-215, policy alone, fresh seeds (lane A)
ALLOWED_MODES |= {'m171-main', 'm171-side', 'm171-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m172_shield_inputs.py', 'research/rsi/m172_shield_eval.py'}   # m172: M172 the final shield's hit times as the policy's inputs: replay + refit per lineage, CP1 / CP2 (lane A)
ALLOWED_MODES |= {'m172-gate', 'm172-cp1', 'm172-cp2'}
ALLOWED_ENTRIES |= {'research/rsi/vid9_whole_game_video.py'}               # vid9: render one stage of the whole Lunatic game film (lane A)
ALLOWED_MODES |= {'vid9-render'}
ALLOWED_ENTRIES |= {'research/rsi/m174_second_round.py', 'research/rsi/m174_cp2_eval.py'}   # m174: M174 second round of the M169 recipe from SAFE-215, training 216..251, CP2 SAFE-251 v SAFE-215 alone (lane A)
ALLOWED_MODES |= {'m174-train', 'm174-cp2', 'm174-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m175_shield_inputs_train.py'}   # m175: M175 M169's recipe from SAFE-215 with M172's shield hit-time inputs appended, training 216..251 (lane B)
ALLOWED_MODES |= {'m175-train'}
ALLOWED_ENTRIES |= {'research/rsi/m175_continue.py', 'research/rsi/m175_cp2_eval.py'}   # m175: continuation path (Amendment A only) + its check; CP2 SAFE-L-251 v SAFE-251 alone (lane B)
ALLOWED_MODES |= {'m175-cont', 'm175-contcheck', 'm175-cp2', 'm175-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m175_continue_a2.py'}   # m175: Amendment A2, a second continuation of a stopped Amendment-A continuation (supervisor NOTE 2026-12-19 08:05; lane B)
ALLOWED_ENTRIES |= {'research/rsi/m174_killers.py'}                           # m174: M174 CP1 report addition, killer of every rollout hit by replay (lane A)
ALLOWED_MODES |= {'m174-killers'}
ALLOWED_ENTRIES |= {'research/rsi/m176_safe_whole_game.py'}                 # m176: M176 SAFE-215 as base of the final stack, whole game on one credit, Hard + Lunatic (lane A)
ALLOWED_MODES |= {'m176-step0', 'm176-w1', 'm176-w2'}
ALLOWED_ENTRIES |= {'research/rsi/m177_alone_whole_game.py'}                # m177: M177 SAFE-215 alone, whole game on one credit, Easy, map (lane A)
ALLOWED_MODES |= {'m177-step0', 'm177-w1', 'm177-w2'}
ALLOWED_ENTRIES |= {'research/rsi/m178_safe_base_fresh.py'}                 # m178: M178 SAFE-215 v SHORT-143 as base of the final stack, whole game, fresh seeds, both arms (lane A)
ALLOWED_MODES |= {'m178-step0', 'm178-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m179_late_caps.py', 'research/rsi/m179_cp1_eval.py', 'research/rsi/m179_cp2_whole_game.py'}   # m179: M179 M174's recipe from SAFE-215 with longer training caps on Stages 4-6, training 216..251; CP1 LATE-251 v SAFE-215 alone; CP2 LATE-251 alone, whole Easy game (lane B)
ALLOWED_MODES |= {'m179-train', 'm179-cp1', 'm179-rest', 'm179-g0', 'm179-g1', 'm179-g2'}
ALLOWED_ENTRIES |= {'research/rsi/m179_safe251_attrib.py'}   # m179 (report only, after CP1 = SUPPORTED): SAFE-251 (M174's control) alone on M179 CP1's rows (lane B)
ALLOWED_MODES |= {'m179-s251', 'm179-s251rest'}
ALLOWED_ENTRIES |= {'research/rsi/m181_fresh_panel.py'}   # m181: M181 LATE-251 / SAFE-251 v SAFE-215, policy alone, fresh five-row panel (lane B)
ALLOWED_MODES |= {'m181-panel', 'm181-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m182_late_refit.py', 'research/rsi/m182_cp1_eval.py'}   # m182: M182 refit on whole late-stage games with moving-laser labels: data, fits, CP1 (lane B)
ALLOWED_MODES |= {'m182-data', 'm182-fit', 'm182-cp1', 'm182-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m180_moving_labels.py', 'research/rsi/m180_cp1_eval.py'}   # m180: M180 M175's recipe with M179's caps and the safe set + shield label on moving-laser hit times, training 216..251 in two segments; CP1 SAFE-M-251 alone on M179's seeds (lane A)
ALLOWED_MODES |= {'m180-train', 'm180-cont', 'm180-cp1', 'm180-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m183_long_round.py', 'research/rsi/m183_cp1_eval.py'}   # m183: M183 a second round with the long training caps from the best policy alone, training 252..287; CP1 LAST-287 / AVG-287 v the base, policy alone (lane A)
ALLOWED_MODES |= {'m183-train', 'm183-cont', 'm183-cp1', 'm183-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m185_move_bomb_swap.py'}   # m185: M185 2 x 2 swap of MOVE / LATE-251 movement and Bomb decisions, policy alone, M182's CP1 seeds (lane B; diagnosis)
ALLOWED_MODES |= {'m185-swap', 'm185-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m186_move_stack.py'}   # m186: M186 MOVE inside the final stack v SAFE-215: gate on M173's seeds, fresh final (lane B)
ALLOWED_MODES |= {'m186-gate', 'm186-final', 'm186-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m187_fresh_hybrid.py'}   # m187: M187 HYB-M v MOVE v LATE-251, policy alone, fresh seeds 190620-190683 (lane A)
ALLOWED_MODES |= {'m187-cp1', 'm187-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m188_skill_kl.py', 'research/rsi/m188_cp1_eval.py'}   # m188: M188 one network MOVE-K = M182's refit + KL to LATE-251's skill head: fits, G0 offline; CP1 alone on M187's panel (lane B)
ALLOWED_MODES |= {'m188-fit', 'm188-cp1', 'm188-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m189_hyb_stack.py'}   # m189: M189 HYB-M (MOVE's moves, LATE-251's Bombs) inside the final stack v M186's committed MOVE / SAFE stacks (lane B)
ALLOWED_MODES |= {'m189-final', 'm189-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m190_move_whole_game.py'}   # m190: M190 MOVE's final stack over the whole Lunatic game on one credit v M178's committed SAFE-215 games (lane A)
ALLOWED_MODES |= {'m190-main', 'm190-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m191_move2_refit.py', 'research/rsi/m191_cp1_eval.py'}   # m191: M191 MOVE-2 = one more on-policy refit round of M182's recipe from MOVE: data, fits; CP1 MOVE-2 v MOVE alone (lane B)
ALLOWED_MODES |= {'m191-data', 'm191-fit', 'm191-cp1', 'm191-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m193_layer_switch.py'}   # m193: M193 HYB-M in the final stack with the death-bomb layer / HOLD1 switched off, CP0 screen + CP1 (lane B)
ALLOWED_MODES |= {'m193-cp0', 'm193-cp1', 'm193-rest0', 'm193-rest1'}
ALLOWED_ENTRIES |= {'research/rsi/m194_hold_threshold.py'}   # m194: M194 the stack's Bomb-hold threshold (cancel a pending Bomb while alive at stock <= 2, or always), CP0 screen + CP1 (lane B)
ALLOWED_MODES |= {'m194-cp0', 'm194-cp1', 'm194-rest0', 'm194-rest1'}
ALLOWED_ENTRIES |= {'research/rsi/m192_mix_stage_policy.py'}   # m192: M192 per-stage policy composition over the whole Lunatic game (MOVE's child on Stages 1-5, SAFE-215's on Stage 6) v M178's committed SAFE-215 games (lane A)
ALLOWED_MODES |= {'m192-main', 'm192-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m192b_mix_hard.py'}   # m192b: M192's per-stage composition on the whole HARD game v M178's committed SAFE-215 Hard games (lane A)
ALLOWED_MODES |= {'m192b-main', 'm192b-rest'}
ALLOWED_ENTRIES |= {'research/rsi/m195_wg_dbonly.py'}   # m195: M195 DBONLY (M194's threshold guard at None) on M192's composition over the whole Lunatic game v M192's own committed MIX games, CP0 + CP1 (lane B)
ALLOWED_MODES |= {'m195-cp0', 'm195-cp1', 'm195-rest0', 'm195-rest1'}
ALLOWED_ENTRIES |= {'research/rsi/m198_bomb_supply.py'}   # m198: the Bomb-supply floor -- a read-only item observer on the open-loop REPLAY of M192's own committed MIX games (lane A)
ALLOWED_MODES |= {'m198-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m200_boss_phase.py'}   # m200: the boss-phase / spell-card hit instrument -- a read-only BOSS observer on the open-loop REPLAY of M192's own committed MIX games (lane A)
ALLOWED_MODES |= {'m200-cp1'}
ALLOWED_ENTRIES |= {'research/rsi/m202_wg_dbonly_hard.py'}   # m202: M202 DBONLY (M194's threshold guard at None) on M192b's composition over the whole HARD game v M192b's own committed MIX Hard games, CP0 + CP1 (lane B)
ALLOWED_MODES |= {'m202-cp0', 'm202-cp1', 'm202-rest0', 'm202-rest1'}
ALLOWED_ENTRIES |= {'research/rsi/m199_phase_release.py'}   # m199: the phase-targeted Bomb release over M195's DBONLY guard -- CP1 re-derives the killer cells on M195's own committed WGDB games (pure replay, M200's read-only observer), CP2 plays the arm on the 36 held-out starts against M195's own committed games (lane A)
ALLOWED_MODES |= {'m199-cp1', 'm199-cp2', 'm199-rest2'}
ALLOWED_ENTRIES |= {'research/rsi/m203_cells_oos.py'}   # m203: is M199's cell selection a 12-game artefact? M200's committed read-only observer over
#                                                      # M195's 36 HELD-OUT committed WGDB games, pure open-loop replay, report only (lane A)
ALLOWED_MODES |= {'m203-cp'}
ID_RE, NAME_RE, ARG_RE = re.compile(r'^[a-z0-9-]{3,60}$'), re.compile(r'^[a-z0-9-]{1,40}$'), re.compile(r'^[A-Za-z0-9_.=-]{1,80}$')


def validate(spec):
    """Return a list of problems (empty = valid)."""
    errs = []
    if not isinstance(spec, dict):
        return ['spec is not an object']
    extra = set(spec) - {'job_id', 'entry', 'timeout_minutes', 'label_procs', 'matrix', 'note'}
    if extra:
        errs.append(f'unknown keys {sorted(extra)}')
    if not isinstance(spec.get('job_id'), str) or not ID_RE.match(spec['job_id']):
        errs.append('bad job_id')
    if spec.get('entry') not in ALLOWED_ENTRIES:
        errs.append('entry not allowed')
    t = spec.get('timeout_minutes')
    if not isinstance(t, int) or isinstance(t, bool) or not 1 <= t <= MAX_TIMEOUT:
        errs.append(f'timeout_minutes must be an int in 1..{MAX_TIMEOUT}')
    lp = spec.get('label_procs', 4)
    if not isinstance(lp, int) or isinstance(lp, bool) or not 1 <= lp <= 8:
        errs.append('label_procs must be an int in 1..8')
    m = spec.get('matrix')
    if not isinstance(m, list) or not 1 <= len(m) <= MAX_JOBS:
        errs.append(f'matrix must have 1..{MAX_JOBS} entries')
        return errs
    names = set()
    for e in m:
        if not isinstance(e, dict) or set(e) != {'name', 'args'}:
            errs.append('matrix entries need exactly name and args')
            continue
        if not isinstance(e['name'], str) or not NAME_RE.match(e['name']) or e['name'] in names:
            errs.append(f'bad or duplicate name {e.get("name")!r}')
        names.add(e['name'])
        a = e['args']
        if not isinstance(a, list) or not a or not all(isinstance(x, str) and ARG_RE.match(x) for x in a):
            errs.append(f'bad args in {e.get("name")!r}')
            continue
        if a[0] not in ALLOWED_MODES:
            errs.append(f'mode {a[0]!r} not allowed')
        if RESERVED & set(a):
            errs.append(f'args may not set {sorted(RESERVED & set(a))}')
    return errs


def changed_specs(rev='HEAD'):
    out = subprocess.run(['git', 'diff-tree', '--no-commit-id', '--name-only', '-r', '--diff-filter=AM', rev],
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout.split()
    return [p for p in out if p.startswith(JOBS) and p.endswith('.json')]


def main():
    specs = changed_specs()
    if len(specs) != 1:
        print(f'expected exactly one job spec in the HEAD commit, found {specs}', file=sys.stderr)
        return 1
    spec = json.loads((ROOT / specs[0]).read_text())
    errs = validate(spec)
    if errs:
        print('invalid spec: ' + '; '.join(errs), file=sys.stderr)
        return 1
    matrix = {'include': [{'name': e['name']} for e in spec['matrix']]}
    print(f'spec={specs[0]}')
    print(f'matrix={json.dumps(matrix, separators=(",", ":"))}')
    print(f'timeout={spec["timeout_minutes"]}')
    print(f'job_id={spec["job_id"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
