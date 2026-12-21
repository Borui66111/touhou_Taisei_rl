# SEALED-5 — sealed-seed generalisation check of milestone 5 (governance G2)

**Task:** brief `claude/taisei-rsi-worker-brief-20261221.md`, lane A 2 with the Cycle 140 amendment (supervisor, 2026-12-21). **Driver:** `research/rsi/sealed5_eval.py` f8461b82…
(the supervisor's fix T-20261128-600 of the two defects in T-20261128-597; not changed by me). **Release:** quality audit run 37 (2026-12-21, range `fdd7734b..6e4b7481`):
"SEALED-5 driver f8461b82, no defect. SEALED-5 may run on f8461b82." **G2 approval record:** T-20261128-596 (human_review, first SEALED-5 commit), quoting the user's 2026-12-01
12:15 SGT approval. The first, blocked attempt is in `../sealed_5_20261221/`; it played no sealed seed.

## Preregistration (ledger event "SEALED-5 preregistration"; written before any sealed episode)

- **Milestone agent (fixed by the supervisor in Cycle 122, before its dev side existed):** SHORT-143 lineage 48600 (sha256 `bb66f088…3247`) with the final stack (FULL + LASER),
  Bombs allowed, deterministic argmax, wall mask on, **Stage 5 Lunatic**, Reimu A, 30,000-frame cap.
- **Dev reference:** `../sealed5_dev_20261218/dev.json` (dev block, 16 episodes): **16/16 genuine clears, 35 deaths, mean 30k value 30,000**, mean alive 17,968.5, 138 Bombs. It is at
  its ceiling, so the gap in clears can only be zero or positive.
- **Reference:** teacher v3-m3 (M37 path, margin 3, wall mask off as committed, no Bombs), same 16 seeds, Stage 5 Lunatic, 30k; it has no dev run.
- **Seeds:** block 5 = **43064–43079**, each played once per player. Order: 16 agent episodes, then 16 teacher episodes, 2 processes; an episode starts only if played + reserved +
  30,015 ≤ **500,000**. The teacher is cut first; seeds not run are reported, not imputed. **If anything fails after the first sealed episode, the run stops there: what exists is
  committed and no seed is played again.**
- **Report-only (no verdict):** clears and genuine clears, deaths, mean 30k value (30,000 if cleared, else alive frames), mean alive, Bombs; gap = dev − sealed. Never used for training,
  tuning, early stopping, checkpoint selection or method choice.

## Pipeline checks (before the preregistration; no sealed seed) — `checks/checks.json`: **all PASS**, 18,591 decisions

| Check | Result |
|---|---|
| Agent, 182200 S5L (committed M166 episode) | identical on all 26 compared fields (16,255 decisions) |
| Teacher, dev 42152 S3E at the 10k cap (committed M37 episode; the driver's fixed check) | trace 2,336 rows, report and laser counts identical |

Disclosed: a first run of these checks was killed by my own shell time limit (580 s) after the teacher check and at the end of the agent check; its files were moved out of the
repository and the checks were run again from an empty folder. Non-sealed episodes only, ≤ 18,591 decisions more.

Environment: library ad79f1f7… (local build; the build path differs from earlier sessions, hence another sha than their 8679355…; the identity checks above cover it), torch 2.9.1,
Intel Xeon @ 2.10 GHz, math env ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41.
