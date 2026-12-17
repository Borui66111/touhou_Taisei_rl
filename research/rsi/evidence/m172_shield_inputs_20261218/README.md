# M172 — The policy sees what the shield sees (lane A, LONG, run 1 of ≤ 3)

Brief `claude/taisei-rsi-worker-brief-20261218-c.md`, lane A 2 (supervisor Cycle 124). ≤ 12.5M decisions (hard 14M), ≤ 3 runs, ≤ 4 days. Drivers `research/rsi/m172_shield_inputs.py` (inputs, replay, refit, gate, export) and `research/rsi/m172_shield_eval.py` (games).

**H172.** With the final shield's predicted hit times in its 18 time-to-impact inputs, the safe-set refit is hit less by lasers and enemy bodies and clears more alone.

## The one change

The function behind x[552:570]. **Old** (what OWN-215 and M169's refits read): M157's swept test (projectiles swept on v1's position model, lasers static). **New** (`Final`): the first-hit frames of the final stack's shield, M166's ARM, computed by the pinned modules in M166's order: the combined fork (fork2 fd2 + v1 projectiles, active lasers, telegraphs) → SWEPT + BODY (M155) → moving lasers `ltc` (M160 / M166). Same 18 held paths, horizon 60, encoding 1 − t / 60. S (the safe set) follows from the same numbers. Network size, skip layer, loss, weight 1.0, 64 rows, 18,816 updates, random streams, start (OWN-215 + Adam), fit 204–209, hold out 210–215: exactly M169's SAFE+SKIP.

**History.** The three histories (projectiles, bodies, lasers) start empty at every episode start. A call whose snapshot frame is lower than the previous call's starts a new episode; in the replay this is checked against the steps log's episode starts on every row (fail closed), in the games one episode runs per process (one start, checked). The same class runs in the replay, the fit's rows and the games.

**Disclosed (QA-20).** These inputs use simulator values that are not on screen (laser `death_time`, `timespan`, `time_shift`, `speed`; the boss's phase frames). "Policy alone" here means no shield and no rule, not "reads only the screen".

## Step 0 and gate (declared before any gate number existed)

**Disclosed:** before this text was committed I ran the replay child once here as a smoke test (lineage 48600, phase 210, a held-out phase): digest-equal, the old inputs equal OWN-215's committed ones, 3 episode starts found on the right rows. While checking it I printed how often the new frames differ from the old ones (60 % of the rows) and saw the killers of its first twelve hits (all projectiles). No gate number (hits announced, unsafe share) was computed, and no refit existed. The gate job replays this phase again on the runner.

**Step 0.**
- Replay of OWN-215's committed phases 204–215, three lineages (36 phases, 903,168 decisions), digest-equal, the stored **old** inputs equal OWN-215's committed ones (sha256 of the inputs and of x[552:570] per phase), the **new** frames stored for every row; episode starts of `Final` = the steps log's.
- Skip layer at zero = the old network (logits bit for bit, three lineages).
- The fit loop with the **old** inputs = M168's own `gate-arm` function for the first 192 updates (state dicts equal), per lineage.
- The new inputs equal the shield's own frames in M166's child: M166's pinned identity episode `id160` (contact `ltc`; S5N 48600 / 185113, made on an Intel runner) run once more with a read-only hook: the shield's frames = `Final`'s on every observation, and the episode still equals the committed one on every field M166 compares.
- The games child: one pipeline game of the new refit (48600, S5E 175453, not counted): x[552:570] = encoded(`Final`'s frames) on every decision, the child's logits = the fit code's model on those inputs, one history start, digest-equal replay.
- **Where it runs (disclosed):** the brief says "local". The replay (≈ 0.9M decisions with the shield's frames on every step) and the fits run on GitHub-hosted runners, one job per lineage (spec `m172-gate-20261218`), because this 2-core session would need about 8 hours; M157's independent recomputation of the old inputs is not repeated there (the committed inputs are the check). The shield check, the skip-zero check and the pipeline game run here.

**Gate, read once, three lineages pooled (summed counts). A miss of either → H172 FALSIFIED at the gate, stop. No other model, weight or input set.**
1. **Inputs.** Among the laser and body hits of the 36 replayed phases (killer = M155's measurement, read-only), the share announced five decisions ahead for the executed move (at decision k − 4 for a hit in step k, same episode, alive: that move's first-hit frame in 1..7) is ≥ **1.5 ×** the old inputs' share **and** ≥ **35 %**.
2. **Refit.** Held-out unsafe share under the **new** S of the new refit (new inputs) ≤ **0.6 ×** that of M169's committed SAFE+SKIP refit (old inputs), on the held-out counting rows of the new S.
- Drift against the old refit: reported, no bar.
- **Fallback:** part 1 fails → the shield's laser model does not reach far enough ahead for a policy; the next step is the motion model, not the policy.

## Step 0 so far (local, 2-core Intel session, library de3bf5d2…, torch 2.9.1, pinned math env)

- **Shield frames = `Final`'s: PASS.** M166's identity episode `id160` (S5N 48600 / 185113): the shield's frames equal `Final`'s on all 15,056 observations, one history start, and the episode equals the committed one on all 23 fields M166 compares (`checks/shield/shield.json`; 15,055 decisions).
- **Skip layer at zero = the old network: PASS** on all three lineages (`checks/skip_zero.json`).
- **Replay child (smoke, not counted, see the disclosure above):** 48600 phase 210: digest-equal, old inputs and x[552:570] equal OWN-215's committed sha256, 25,091 block calls for 25,088 rows in 3 episodes, the 3 episode starts of `Final` on the steps log's rows; 622 s for the phase on one core.
- Open: the 36 replays, the loop identity and the fits (runner job `m172-gate-20261218`), the games child's pipeline (after the export).

## Preregistration of the chain (before any game)

Value = cap if cleared, else alive frames. D = NEW − OLD genuine clears. R = mean over the rows of the mean-value ratio. Three lineages. NEW = the refit on the new inputs (exported after the gate PASS, logits equal to the fit); OLD = M169's committed SAFE+SKIP refit (old inputs), as M171's ARM. "Unambiguous" = every bar met, all clears genuine, integrity clean.

**CP1 (≈ 2.8M, NEW only, M171's seeds on purpose):** S5E 175732–175747, S5N 175748–175763 (30k), S6E 175796–175811 (40k), S4H 175716–175731 (20k); 192 pairs. **Control = M171's committed refit games (paid; known by then: disclosed).** LB = laser + body hits per 1,000 alive decisions, NEW ÷ OLD; ALL = every hit per 1,000, NEW ÷ OLD (each summed over all games of the arm).
- **PASS** iff LB ≤ **0.75** and ALL ≤ **0.92** and D ≥ **0**. **FALSIFIED** iff ALL ≥ **1.00** or D ≤ **−8**. Else stop and wake the supervisor.

**CP2 = final (≈ 8M, both arms), fresh seeds 175812–175891:** S3H 175812–175827, S4H 175828–175843 (20k), S5E 175844–175859, S5N 175860–175875 (30k), S6E 175876–175891 (40k); 240 pairs. Opens on an unambiguous CP1 PASS (self-continue) or an "M172 Amendment A" citing CP1.
- **SUPPORTED** iff D ≥ **+16** and R ≥ **1.04**, all clears genuine, the lowest-seed NEW clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ **+2** or R < **1.00**. Else INDETERMINATE.

**Report:** hits per 1,000 alive by killer (laser, body, end point, swept only), real lives lost per 1,000, share of hits after a visible alarm, unsafe share in play, death-bomb recall, alive frames per lost life; by row and lineage; how often the new inputs differ from the old ones.

**If M171 is FALSIFIED:** step 0 and the gate are finished, then stop (no CP1).

**Budget:** ≤ 12.5M, hard 14M (step 0 ≤ 1.3M, CP1 ≈ 2.8M, CP2 ≈ 8M). CP1 9 shards, CP2 12; jobs ≤ 330 min, ≤ 3 per spec. A runner job that fails before any episode may be relaunched unchanged, disclosed (failed outputs moved first, T-20261128-538); crashes follow T-20261128-470.

**Limits, known in advance.** CP1's control games and seeds are M171's, read before CP1 plays. Three lineages share the seeds. The new inputs read simulator values that are not on screen (QA-20). A one-frame reaction is not human-like. Nothing here speaks about the full stack.
