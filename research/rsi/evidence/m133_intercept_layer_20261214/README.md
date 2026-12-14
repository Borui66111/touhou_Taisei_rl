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

## CP1 — H133 FALSIFIED (final)

Prereg **T-20261128-429 @ 8a7b08c9**; spec @ 30bbe16d → fan-out run **49183706178** (cp1-48500 Xeon 6975P-C 6.5 min,
cp1-48600 Xeon 6973P-C 7.4 min, cp1-48700 EPYC 7763 9.6 min); 96/96 rc 0, nothing cut, **1,034,400 decisions**;
`collect` → `cp1.json`; `recompute --cp cp1` reproduced the rule.

Pooled val S1 Easy 20k, 48 episodes per arm:

| | REF (M81 SHIELD) | ARM (+ intercept) |
|---|---|---|
| confirmed pickups | 50,227 | **50,031 (0.996×)** |
| items lost | 16,378 | 9,713 |
| share | 0.754 | **0.837 (+0.083)** |
| genuine clears | **48/48** | **31/48** (11 / 13 / 7 by lineage) |
| deaths | 1 | 74 (all `bullet_only`, all below POC) |
| Bombs | 0 | 0 |
| decisions | 577,788 | 456,612 |

→ **FALSIFIED** (both falsifiers: pickups 0.996 < 1.02 × REF, clears 31 ≤ 48 − 4). All clears genuine.

Mechanism (report only):
- The layer reaches items: the gate is true on 53 % of decisions and changes the action on 38 %; lost items fall 41 %,
  and pickups per decision rise 1.26× (0.110 vs 0.087). It never climbs (0 decisions above POC in either arm).
- The survival cost cancels the gain: the ARM dies 74 times (REF 1), so it plays 21 % fewer decisions and its total
  pickups stay level. Shield overrides 17,325 vs 3,101; 15,250 of the ARM's overrides fall on layer-changed decisions.
- Pickups by type (ARM vs REF): point (1) 32,403 vs 39,013 (fewer frames alive), power (2) 8,656 vs 4,834,
  mini-power (3) 5,531 vs 3,663, (4) 3,288 vs 2,704.

**Reading (brief fallback): collection is limited by survival, not by reach.** Horizontal chasing in the lower band
already collects most reachable items (share +8 points), but it walks the E28r policy out of its own dodge lines into
bullets the v1 shield cannot rescue. P2 is parked again.
