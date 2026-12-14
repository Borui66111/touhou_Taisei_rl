# M133 — lower-band horizontal intercept layer on the M81 Stage 1 Easy shield stack (lane A, P2, eval only)

Brief `claude/taisei-rsi-worker-brief-20261214-d.md`, lane A, M133 (supervisor Cycle 93). Code:
`research/rsi/intercept_layer.py` (new, pure, imports only `math`), `research/rsi/m133_intercept_layer.py` (thin wrapper
over the pinned M130 driver `m130_poc_layer.py` 1db53a91…, never edited), `research/rsi/test_m133_intercept_layer.py`
(14 tests).

**H133:** an observation-only layer that only changes the **horizontal** component of the policy action toward a falling
item the player can reach, never climbing, placed before the unchanged M81 ShieldGuard, raises Stage 1 Easy pickups
without losing clears.

## Item fields and exact formulas (read from `my_test/native_rl/obs_tskill3.py` before the preregistration)

TSKILL3 v1 row x (612 floats): x[0:546] base (x[1] = player y / 560, screen y grows downward; x[8] = boss active), then
`obs_tskill3.FIELDS` from index 546: 4 walls, 2 velocity, 18 TTI, then 8 nearest items × 5 at x[570:610]
(`item_block`: sorted by squared distance; per item `[dx/480, dy/560, power, point, other]` with dx = item.x − player.x,
dy = item.y − player.y; empty slot = all zeros).

- player y (px) = x[1] · 560; boss active = x[8] ≥ 0.5.
- item k (k = 0..7): dx_k = x[570 + 5k] · 480 px, dy_k = x[571 + 5k] · 560 px; dy < 0 = above the player.
- **gate** = boss inactive AND player y ≥ 300 px AND ≥ 1 item k with |dx_k| > 10 AND dy_k < 0 AND |dx_k| ≤ |dy_k|
  (empty slots never qualify: dx = dy = 0).
- **target** = the qualifying item with the smallest |dy| (ties: lower slot index = nearer item).
- **proposal** = horizontal sign(dx_target), the policy action's own vertical component and focus flag kept
  (`ppo_v2.DIRECTIONS`; never vertical up unless the policy chose it); masked proposal → policy action; gate false →
  policy action unchanged. Then `tti_shield.shield_action(x, masked logits, proposal, h* = 30)` — M81's shield call.

## Arms (deterministic argmax, wall mask on, skills none / Bombs 0, 20k cap; E28r children e28r_s3ppo_of_<p>)

- REF = the M81 SHIELD stack exactly (`m81_tti_shield.ShieldGuard`, h* 30; pinned ac5913c9…).
- ARM = REF + intercept layer = M130's `PocShieldGuard` composition with `poc_layer` → `intercept_layer` and the gate
  `intercept_layer.select_target` (subclass `InterceptShieldGuard`, nothing else changed).
- Both: pinned `pickup_meter.py` (dfb37ae8…), M97's native observer, M130's position recorder.

## Seeds (lane A block 157000–157999, scanned free: 0 evidence / ledger hits)

CP1 val 157000–157015 × 3 lineages × 2 arms (96 episodes); ARM pipelines 157990 / 157991 / 157992 (48500 / 48600 /
48700); dev 42152–42167 only for the step-0 identity / layer-off episodes (48600 / 42152) and CP2 (code-gated on a
committed unambiguous M133 CP1).

## Criteria (brief verbatim; share = pickups / (pickups + lost), pooled)

- CP1: PASS iff ARM pickups ≥ 1.05 × REF AND share ≥ REF + 0.04 AND clears ≥ REF − 1 AND deaths ≤ REF + 4 AND Bombs 0.
  Unambiguous (self-continue) iff ≥ 1.08 × AND share ≥ REF + 0.06 AND clears ≥ REF AND deaths ≤ REF + 2.
  FALSIFIED iff pickups < 1.02 × REF OR clears ≤ REF − 4 (final). Else stop and wake the supervisor.
- CP2 (dev, both arms; REF must reproduce the committed M81 CP3 dev clears / deaths per episode, fail closed):
  SUPPORTED iff ARM pickups ≥ 1.05 × REF pooled AND ARM > REF on 3/3 lineages AND share ≥ REF + 0.04 AND ARM clears ≥
  47/48 AND deaths ≤ REF + 4 AND Bombs 0 AND every ARM clear genuine AND the lowest-seed ARM clear replays
  digest-equal. FALSIFIED iff pickups < 1.02 × OR clears ≤ 44/48; else INDETERMINATE.
- Budget ≤ 2.0M decisions, hard stop 2.4M; checks ≤ 200,000; CP1 3 jobs × 641,000.

## Step 0 checks — PASS (93,620 decisions; local 2 cores, pinned math env; library 46d134a0…, validate_rebuilt_sim PASS)

`checks/checks.json` (M130's checks unchanged + M133 additions):
- Pins (m81, m74, m73, pickup_meter, tti_shield, m97), 3 model gates, M81 CP3 manifests OK, h* = 30; seed block free.
- **REF identity exact** vs committed M81 CP3 S1E dev 48600 / 42152 (report, trace, shield rows, every M81 field);
  **layer-off == REF** on the same episode.
- ARM pipelines (all 3 cleared genuinely; deaths 2 / 1 / 1): gate true on 5,757 / 5,881 / 5,794 decisions, layer
  changed 4,146 / 3,929 / 4,266, 0 final actions masked, one shield row per decision, power consistency 1.0,
  0 impossible pickups, **0 layer-made vertical or focus changes**, open-loop replays digest-equal 3/3.
- Note: M130's check record still names `poc_layer_sha256` (its own field); the M133 layer's sha is
  `intercept_layer_sha256`.
