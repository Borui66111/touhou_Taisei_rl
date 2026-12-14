#!/usr/bin/env python3
"""M130 (LONG, lane A): shield-gated POC pickup layer on the M81 Stage 1 Easy shield stack. No training.

Brief claude/taisei-rsi-worker-brief-20261214-c.md, lane A section (supervisor Cycle 92).
H130: an observation-only layer that moves the player toward the auto-collect line (POC, y < 160) whenever items are
above it, placed between the policy and the unchanged M81 shield, raises confirmed Stage 1 Easy pickups and the
collected share without losing clears.

Arms (both deterministic argmax, wall mask on, skills NONE / Bombs 0, TSKILL3 v1 installed by m54._install, 20k cap,
torch_ppo.evaluate exactly as m81_tti_shield.cmd_episode; E28r children e28r_s3ppo_of_<p>, sha-gated on M63's
SHA256SUMS):
  REF = the M81 SHIELD stack exactly: movement_guard = m81_tti_shield.ShieldGuard(Capture, h* = 30), unchanged.
  ARM = REF + poc_layer: movement_guard = PocShieldGuard (below). It rebuilds the policy's masked logits exactly as
        ShieldGuard does (same mask call), applies ShieldGuard's fail-closed check (policy argmax == evaluate's
        action), asks poc_layer.propose (gate = pinned m74_gate_teacher.gate1_from_features) for a proposal, and
        passes the proposal to the M81 shield function tti_shield.shield_action(x, masked logits, proposal, 30) --
        the exact call ShieldGuard makes with the policy action. ShieldGuard.__call__ itself cannot take the proposal
        (its argmax assertion would fail closed on every changed decision), so the composition is re-stated here;
        with the layer disabled ('armoff') PocShieldGuard is checked to equal ShieldGuard on every field (step 0).
Both arms run the pinned pickup_meter (read-only), M97's native-state observer (genuine-clear flags) and a read-only
position recorder (pre-step player y, alive, stored power) under evaluate.

Seeds (lane A block 155000-155999, scanned in step 0): CP1 val 155000-155015 x 3 lineages, ARM pipelines
155990 / 155991 / 155992 (48500 / 48600 / 48700); dev 42152-42167 only for the step-0 identity episodes
(48600 / 42152-42154, recomputing committed M81 CP3 files) and CP2 (code-gated on a committed unambiguous CP1).
Modes: children episode / replay; orchestration checks / m130-cp1 / m130-cp2 (runner) / collect / recompute.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
import time
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'my_test'))
import poc_layer  # noqa: E402  (pure)
import tti_shield  # noqa: E402  (pure)
import pickup_meter as pm  # noqa: E402  (pure at import)
import m57_death_anatomy as m57  # noqa: E402  (pure at import)

TASK_ID = 'M130'
PREREG_MARK = 'M130 preregistration'
CP1_MARK = 'M130 CP1'
LEDGER = HERE / 'trajectory' / 'events.jsonl'
OUT_DIR = HERE / 'evidence' / 'm130_poc_layer_20261214'
RESULTS = HERE / 'fanout' / 'results'
M81_DIR = HERE / 'evidence' / 'm81_tti_shield_20261209'
M63_DIR = HERE / 'evidence' / 'm63_e28r_replicate_20261203'
PINS = {'m81_tti_shield.py': 'ac5913c9b63656b18f6237b7eb5bbc184b5e2224f9942ed30586583d14450ea0',
        'm74_gate_teacher.py': 'ab7034c314386fd633508b85e7a11a251b6c009535b9e854f9e24f43683b3bfb',
        'm73_poc_teacher.py': '11a93e02bfa6b9f493754949c0d2a801e178cf7127278e19f1b3b5dd343410c8',
        'pickup_meter.py': 'dfb37ae84a161aa71659dd1542ab6da8b10be9a9c8bbaf81b76cd8899d635b07',
        'tti_shield.py': '1ceaa6d46690fd9d2448f484c836268509b892a1388c30b9eafadb419f055ccd',
        'm97_s3_clear_confirm.py': 'dfb0df9710e2ee75e1844d8a3ac502134ab64fbae69d9b72e76c54eb4728f4cf'}
PARENTS = [48500, 48600, 48700]
E28R = [f'e28r_s3ppo_of_{p}' for p in PARENTS]
H = 30                                          # M81 h* (cp1/cp1.json)
STAGE, EASY, CAP, EP_SLACK = 1, 1, 20_000, 15
EP_WORST = CAP + EP_SLACK
ARMS = ('ref', 'arm')
VAL = list(range(155000, 155016))
PIPE = {48500: 155990, 48600: 155991, 48700: 155992}
DEV = list(range(42152, 42168))
IDENTITY = [(48600, s) for s in (42152, 42153, 42154)]
LAYEROFF = (48600, 42152)
BLOCK = (155000, 155999)
LANE_A = (150000, 159999)
SEALED = set(range(43000, 43100))
USED = [(104000, 109999), (120000, 149999), (152000, 154999), (160000, 169999), (42152, 42167), (43000, 43099)]
TEXT_NOT_SEED = {}
# exact 6-digit text hits that sit inside a 64-hex sha256 value in metrics (not seeds): (event id, value) -> key
TEXT_IN_SHA = {('T-20261128-403', 155282): 'tti_fork_comb_sha256', ('T-20261128-406', 155282): 'tti_fork_comb_sha256'}
CHECKS_LIMIT = 300_000
JOB_WORST = len(ARMS) * len(VAL) * EP_WORST    # 640,480
JOB_STOP = 641_000
REPLAY_RESERVE = 25_000
BUDGET, HARD_STOP = 4_000_000, 4_800_000
JOBS = {'cp1': 'm130-cp1-20261214', 'cp2': 'm130-cp2-20261214'}
M81_REF_EASY_DEV = {'clears': 48, 'deaths': 4}   # M81 CP3 s1d1 (cp3/cp3.json rule.easy)
# ---- criteria (brief verbatim; Fractions, exact)
CP1_PASS = {'pick': Fraction(110, 100), 'share': Fraction(8, 100), 'clear_slack': 1, 'death_slack': 4}
CP1_UNAMB = {'pick': Fraction(115, 100), 'share': Fraction(12, 100), 'clear_slack': 0, 'death_slack': 2}
FALSIFY_PICK, FALSIFY_CLEAR_DROP = Fraction(105, 100), 4
CP2_PICK, CP2_SHARE, CP2_MIN_CLEARS, CP2_DEATH_SLACK, CP2_FALSIFY_CLEARS = Fraction(110, 100), Fraction(8, 100), 47, 4, 44
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
read_gz, write_gz, sha256 = m57.read_gz, m57.write_gz, m57.sha256


# ------------------------------------------------------------------ pins, ledger
def check_pins():
    bad = {}
    for f, want in PINS.items():
        got = sha256(HERE / f)
        if got != want:
            bad[f] = got
    if bad:
        raise SystemExit(f'pinned file differs: {bad}')
    return True


def _events():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def prereg_id():
    for e in _events():
        if (e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith(PREREG_MARK)
                and e.get('metrics', {}).get('task') == TASK_ID):
            return e['event_id']
    return None


def cp1_event():
    for e in _events():
        if (e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK)
                and e.get('metrics', {}).get('task') == TASK_ID):
            return e
    return None


def cp2_open():
    """CP2 needs the committed CP1 measurement with an unambiguous pass (self-continue rule), after the prereg."""
    e = cp1_event()
    return bool(prereg_id() and e and e['metrics'].get('cp1_unambiguous') is True
                and e['metrics'].get('cp1_verdict') == 'PASS_UNAMBIGUOUS')


def cand_of(p):
    return f'e28r_s3ppo_of_{int(p)}'


def lineage_of(cand):
    return int(cand.rsplit('_', 1)[1])


def model_path(cand):
    return M63_DIR / cand / 'model.pt'


def model_sha_ok(cand):
    import m81_tti_shield as m81
    return sha256(model_path(cand)) == m81.committed_sha(M63_DIR / 'SHA256SUMS', f'{cand}/model.pt')


def m81_prefix(p, s):
    return M81_DIR / 'cp3' / 's1d1' / cand_of(p) / 'shield' / str(s)


def seed_allowed(kind, arm, p, s):
    s, p = int(s), int(p)
    if s in SEALED or p not in PARENTS or arm not in ('ref', 'arm', 'armoff'):
        return False
    if kind == 'identity':
        return arm == 'ref' and (p, s) in IDENTITY
    if kind == 'layeroff':
        return arm == 'armoff' and (p, s) == LAYEROFF
    if kind == 'pipeline':
        return arm == 'arm' and PIPE[p] == s
    if kind == 'cp1':
        return arm in ARMS and s in VAL and prereg_id() is not None
    if kind == 'cp2':
        return arm in ARMS and s in DEV and cp2_open()
    return False


# ------------------------------------------------------------------ run-time harness
class PocShieldGuard:
    """M81 ShieldGuard's computation with the POC layer between the policy and the shield (see module doc).
    rows: ShieldGuard's 5 columns [policy move, final, shield override, t(proposal), t_new];
    layer_rows: [gate, proposal, layer changed, masked proposal kept, final action unmasked]."""

    def __init__(self, cap, h, layer=True, gate_fn=None):
        if gate_fn is None:
            import m74_gate_teacher as m74
            gate_fn = m74.gate1_from_features
        self.cap, self.h, self.layer, self.gate_fn = cap, h, bool(layer), gate_fn
        self.rows, self.layer_rows = [], []

    def __call__(self, obs, move):
        from native_rl.ppo_v2 import movement_action_mask, apply_movement_mask
        lg = apply_movement_mask(self.cap.logits, [movement_action_mask(obs)])
        if int(lg.argmax(dim=1).item()) != int(move):
            raise RuntimeError('guard: policy argmax != evaluate action (fail closed)')
        x = self.cap.x[0].tolist()
        lgl = lg[0].tolist()
        if self.layer:
            prop, li = poc_layer.propose(x, lgl, int(move), self.gate_fn)
        else:
            prop, li = int(move), {'gate': None, 'masked_proposal': False}
        a, over, info = tti_shield.shield_action(x, lgl, int(prop), self.h)
        self.rows.append([int(move), int(a), int(over), info.get('t_chosen'), info.get('t_new')])
        if self.layer:
            self.layer_rows.append([int(bool(li['gate'])), int(prop), int(prop != int(move)),
                                    int(li['masked_proposal']), int(lgl[int(a)] != float('-inf'))])
        return int(a)


def make_recorder(base, rows):
    """Read-only: per decision the pre-step [player y (px, 2 dp), alive, stored power, difficulty, stage]."""

    class PosRec(base):
        def step(self, action):
            st = self.prev[0]
            p = st.player
            rows.append([round(float(p.position.y), 2), int(p.alive), int(p.stored_power), int(st.difficulty),
                         int(st.stage_id)])
            return super().step(action)
    return PosRec


def _single_thread():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def cmd_episode(a):
    """One Stage 1 Easy 20k episode of an E28r child, arm ref / arm / armoff (see module doc)."""
    import torch  # noqa: F401
    import m54_stage3_curriculum as m54
    import m81_tti_shield as m81
    import m97_s3_clear_confirm as m97
    import m7_stage3_lasers as m7
    from native_rl import torch_ppo
    from native_rl.env import EnvConfig, REWARD_PRESETS
    check_pins()
    p, seed = lineage_of(a.cand), int(a.seed)
    if a.cand not in E28R or not seed_allowed(a.kind, a.arm, p, seed):
        sys.exit('M130 episode: cand / kind / arm / seed not allowed')
    if not model_sha_ok(a.cand):
        sys.exit('model sha256 mismatch')
    _single_thread()
    m54._install()
    prefix = pathlib.Path(a.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pos = []
    meter = pm.EpisodeMeter()
    torch_ppo.TaiseiEnv = m97.make_obs_class(torch_ppo.TaiseiEnv, f'{prefix}.m97obs.json')
    torch_ppo.TaiseiEnv = make_recorder(torch_ppo.TaiseiEnv, pos)
    torch_ppo.TaiseiEnv = pm.make_meter_env(torch_ppo.TaiseiEnv, meter)
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=STAGE, difficulty=EASY,
                    practice=False, max_frames=CAP, **REWARD_PRESETS['v2.1'])
    orig = torch_ppo.load_policy
    holder = {'g': None}

    def load(path, device):
        model, meta = orig(path, device)
        holder['cap'] = m81.Capture(model)
        return model, meta
    torch_ppo.load_policy = load

    class G:
        def __call__(self, obs, move):
            if holder['g'] is None:
                holder['g'] = (m81.ShieldGuard(holder['cap'], H) if a.arm == 'ref'
                               else PocShieldGuard(holder['cap'], H, layer=(a.arm == 'arm')))
            return holder['g'](obs, move)
    trace, full = [], []
    t0 = time.time()

    def cb(r):
        trace.append([r['movement_action'], r['movement_before_guard'], int(r['movement_guard_applied']),
                      int(r['pre']['alive']), int(r['post']['alive']), int(r['pre']['deaths'])])
        full.append({'pre': r['pre'], 'post': r['post'], 'seed': r['seed'], 'action_index': r['action_index']})
    reps = torch_ppo.evaluate(cfg, str(model_path(a.cand)), episodes=1, seed=seed, sampled=False, trace_callback=cb,
                              force_skill_none=True, movement_mask=True, movement_guard=G())
    rep = dict(reps[0])
    fatal = m7.classify_fatal(full)
    fatal.pop('events', None)
    g = holder['g']
    res = {'cand': a.cand, 'arm': a.arm, 'kind': a.kind, 'h': H, 'stage': STAGE, 'difficulty': EASY, 'seed': seed,
           'cap': CAP, 'report': rep, 'decisions': len(trace), 'overrides': sum(r[2] for r in trace),
           'wall_s': round(time.time() - t0, 1), 'fatal': fatal, 'model_sha256': sha256(model_path(a.cand)),
           'meter': meter.summary(), 'difficulty_values': sorted({r[3] for r in pos}),
           'stage_values': sorted({r[4] for r in pos}), 'bombs': m81.bombs(rep),
           'final_stored_power': pos[-1][2] if pos else None}
    write_gz(f'{prefix}.trace.jsonl.gz', trace)
    if g is not None and g.rows:
        write_gz(f'{prefix}.shield.jsonl.gz', g.rows)
    if g is not None and getattr(g, 'layer_rows', None):
        write_gz(f'{prefix}.layer.jsonl.gz', g.layer_rows)
    write_gz(f'{prefix}.pos.jsonl.gz', pos)
    pathlib.Path(f'{prefix}.json').write_text(json.dumps(res, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('cand', 'arm', 'seed', 'decisions', 'overrides')}
                     | {'cleared': rep.get('cleared'), 'deaths': rep.get('deaths'),
                        'pickups': res['meter']['confirmed_item_pickups']}))
    sys.stdout.flush()
    # M97's observer writes its record in __exit__ (already left by evaluate's `with`)
    os._exit(0)


def cmd_replay(a):
    """Open-loop replay through M97's replay child (pinned, unchanged): fresh process, executed actions, skill 0."""
    import m97_s3_clear_confirm as m97
    check_pins()
    return m97.cmd_replay(a)


# ------------------------------------------------------------------ pure: episode summaries and rules
def genuine(ep, obs):
    """M97's genuine-clear checks (pinned m97.genuine_clear) + brief: stage 1 at every step, no unexplained
    invulnerability, logical frame < cap."""
    import m97_s3_clear_confirm as m97
    ok, failed = m97.genuine_clear(ep, obs)
    extra = {'stage_1': ep.get('stage_values') == [STAGE],
             'no_unexplained_invulnerability': int(obs.get('invulnerable_unexplained_alive_frames', 1)) == 0,
             'logical_frame_below_cap': int(obs.get('final', {}).get('logical_frame', CAP + 1)) < CAP + 1}
    failed = sorted(set(failed) | {k for k, v in extra.items() if not v})
    return ok and all(extra.values()), failed


def pos_mechanism(pos, trace):
    """Alive share above POC, deaths above / below POC (pre-step y of the fatal decision)."""
    alive = [r for r in pos if r[1]]
    above = sum(1 for r in alive if r[0] < pm.POC_Y)
    d_above = d_below = 0
    for r, t in zip(pos, trace):
        if t[3] and not t[4]:
            if r[0] < pm.POC_Y:
                d_above += 1
            else:
                d_below += 1
    return {'alive_decisions': len(alive), 'alive_above_poc': above, 'deaths_above_poc': d_above,
            'deaths_below_poc': d_below}


def layer_mechanism(layer_rows, shield_rows, trace):
    """Gate-true, layer-changed, shield overrides (all decisions and on layer-changed decisions), alive-only too."""
    n = len(layer_rows)
    alive = [t[3] for t in trace[:n]]
    return {'guard_decisions': n, 'gate_true': sum(r[0] for r in layer_rows),
            'layer_changed': sum(r[2] for r in layer_rows), 'masked_proposal_kept': sum(r[3] for r in layer_rows),
            'final_masked': sum(1 for r in layer_rows if not r[4]),
            'alive_gate_true': sum(r[0] for r, al in zip(layer_rows, alive) if al),
            'alive_layer_changed': sum(r[2] for r, al in zip(layer_rows, alive) if al),
            'shield_overrides': sum(r[2] for r in shield_rows),
            'shield_overrides_on_layer_changed': sum(s[2] for s, r in zip(shield_rows, layer_rows) if r[2])}


def summarize_episode(prefix):
    prefix = str(prefix)
    ep = json.loads(pathlib.Path(f'{prefix}.json').read_text())
    obs = json.loads(pathlib.Path(f'{prefix}.m97obs.json').read_text())
    rep, m = ep['report'], ep['meter']
    gen, failed = genuine(ep, obs) if rep.get('cleared') else (False, [])
    trace = read_gz(f'{prefix}.trace.jsonl.gz')
    s = {'cand': ep['cand'], 'lineage': lineage_of(ep['cand']), 'arm': ep['arm'], 'seed': ep['seed'],
         'cleared': bool(rep.get('cleared')), 'genuine': bool(gen), 'genuine_failed': failed,
         'deaths': int(rep.get('deaths', 0)), 'bombs': int(ep['bombs']), 'frames': int(rep['frames']),
         'decisions': int(ep['decisions']), 'pickups': int(m['confirmed_item_pickups']),
         'lost': int(m['items_lost']), 'pickups_by_class': {c: int(m[f'{c}_pickups']) for c in pm.CLASSES},
         'lost_by_class': m['lost_by_class'], 'pickups_by_type': m['pickups_by_type'],
         'pickups_by_y_band': m['pickups_by_y_band'], 'power_eligible': m['power_check']['eligible'],
         'power_consistent': m['power_check']['consistent'], 'impossible': int(m['impossible_pickups']),
         'score': int(rep.get('score', 0)), 'point_item_value': int(rep.get('point_item_value', 0)),
         'final_stored_power': ep.get('final_stored_power'), 'overrides_trace': int(ep['overrides']),
         'fatal': {k: v for k, v in (ep.get('fatal') or {}).items() if isinstance(v, int)}}
    s.update(pos_mechanism(read_gz(f'{prefix}.pos.jsonl.gz'), trace))
    sh = pathlib.Path(f'{prefix}.shield.jsonl.gz')
    shield_rows = read_gz(sh) if sh.exists() else []
    s['shield_overrides'] = sum(r[2] for r in shield_rows)
    s['shield_rows'] = len(shield_rows)
    ly = pathlib.Path(f'{prefix}.layer.jsonl.gz')
    if ly.exists():
        s['layer'] = layer_mechanism(read_gz(ly), shield_rows, trace)
    return s


def pool(eps):
    """Pooled sums of a list of episode summaries."""
    out = {k: sum(e[k] for e in eps) for k in ('pickups', 'lost', 'deaths', 'bombs', 'decisions', 'impossible',
                                               'power_eligible', 'power_consistent', 'alive_decisions',
                                               'alive_above_poc', 'deaths_above_poc', 'deaths_below_poc',
                                               'shield_overrides', 'shield_rows', 'score')}
    out['clears'] = sum(int(e['cleared']) for e in eps)
    out['genuine_clears'] = sum(int(e['genuine']) for e in eps)
    out['episodes'] = len(eps)
    out['share'] = Fraction(out['pickups'], out['pickups'] + out['lost']) if out['pickups'] + out['lost'] else None
    for key in ('pickups_by_class', 'lost_by_class', 'pickups_by_type', 'pickups_by_y_band', 'fatal'):
        acc = {}
        for e in eps:
            for k, v in e[key].items():
                acc[k] = acc.get(k, 0) + v
        out[key] = dict(sorted(acc.items()))
    if all('layer' in e for e in eps) and eps:
        out['layer'] = {k: sum(e['layer'][k] for e in eps) for k in eps[0]['layer']}
    out['mean_final_stored_power'] = (Fraction(sum(int(e['final_stored_power'] or 0) for e in eps), len(eps))
                                      if eps else None)
    return out


def cp1_rule(ref, arm):
    """Brief CP1 verbatim. ref / arm: pooled dicts (pickups, share, clears, deaths, bombs). Clears = reported clears;
    a non-genuine reported clear in either arm blocks self-continuation (integrity stop)."""
    ratio = Fraction(arm['pickups'], ref['pickups'])
    dshare = arm['share'] - ref['share']
    integrity = arm['genuine_clears'] == arm['clears'] and ref['genuine_clears'] == ref['clears']

    def cond(t):
        return {'pickups': ratio >= t['pick'], 'share': dshare >= t['share'],
                'clears': arm['clears'] >= ref['clears'] - t['clear_slack'],
                'deaths': arm['deaths'] <= ref['deaths'] + t['death_slack'], 'bombs': arm['bombs'] == 0}
    c, u = cond(CP1_PASS), cond(CP1_UNAMB)
    falsified = ratio < FALSIFY_PICK or arm['clears'] <= ref['clears'] - FALSIFY_CLEAR_DROP
    passed = all(c.values())
    unamb = passed and all(u.values()) and integrity
    v = ('FALSIFIED' if falsified else 'PASS_UNAMBIGUOUS' if unamb else 'PASS_STOP' if passed else 'MISS_STOP')
    return {'verdict': v, 'cp1_pass': passed, 'cp1_unambiguous': unamb, 'falsified': falsified,
            'conditions': c, 'unambiguous_conditions': u, 'integrity_all_clears_genuine': integrity,
            'pickup_ratio': ratio, 'share_ref': ref['share'], 'share_arm': arm['share'], 'share_delta': dshare}


def lowest_clear(eps):
    c = sorted((e['seed'], e['lineage']) for e in eps if e['cleared'])
    return c[0] if c else None


def cp2_rule(ref, arm, per_lineage, ref_reproduced, replay_ok):
    """Brief CP2 verbatim. per_lineage: {p: (ref pickups, arm pickups)}."""
    ratio = Fraction(arm['pickups'], ref['pickups'])
    dshare = arm['share'] - ref['share']
    c = {'pickups': ratio >= CP2_PICK, 'lineages': sum(1 for r, x in per_lineage.values() if x > r) == len(PARENTS),
         'share': dshare >= CP2_SHARE, 'clears': arm['clears'] >= CP2_MIN_CLEARS,
         'deaths': arm['deaths'] <= ref['deaths'] + CP2_DEATH_SLACK, 'bombs': arm['bombs'] == 0,
         'all_clears_genuine': arm['genuine_clears'] == arm['clears'], 'replay_digest_equal': bool(replay_ok)}
    falsified = ratio < FALSIFY_PICK or arm['clears'] <= CP2_FALSIFY_CLEARS
    if not ref_reproduced:
        v = 'REF_NOT_REPRODUCED'
    else:
        v = 'SUPPORTED' if all(c.values()) and not falsified else 'FALSIFIED' if falsified else 'INDETERMINATE'
    return {'verdict': v, 'conditions': c, 'falsified': falsified, 'pickup_ratio': ratio, 'share_delta': dshare,
            'ref_reproduced': bool(ref_reproduced), 'per_lineage': per_lineage}


# ------------------------------------------------------------------ orchestration helpers
def _lib(a):
    return ['--library', a.library, '--resource-path', a.resource_path]


def _ep_prefix(root, arm, cand, seed):
    return pathlib.Path(root) / arm / cand / str(seed)


def run_episodes(a, out, bud, specs, kind):
    """specs: [(arm, cand, seed)] -> one child per episode, pooled over a.nproc threads (M81's pool / budget)."""
    import m81_tti_shield as m81

    def job(arm, cand, seed):
        prefix = _ep_prefix(out, arm, cand, seed)
        key = f'{arm}_{cand}_{seed}'
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, EP_WORST):
            raise RuntimeError(f'{kind} hard stop')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m81._run(ME + ['episode', *_lib(a), '--cand', cand, '--seed', str(seed), '--arm', arm,
                                  '--kind', kind, '--out-prefix', str(prefix)], f'{prefix}.log', timeout=3 * 3600)
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else EP_WORST
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
        pathlib.Path(f'{prefix}.log').unlink(missing_ok=True)
    return m81.pool_run([lambda s=s: job(*s) for s in specs], a.nproc)


def seed_scan(block=BLOCK):
    """M125's scan rule on the M130 block: evidence + runner-result seed-keyed integers, ledger seed keys, exact
    6-digit ledger text tokens, used / forbidden ranges."""
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m130_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m130-')
    evs = [e for e in _events() if not str(e.get('intervention', '')).startswith(TASK_ID)]
    led = [(e['event_id'], v) for e in evs for v in m64._seed_values(e)]
    lo, hi = block
    pat = r'(?<![\d.])\d{6}(?![\d.])'
    txt, excused = [], []
    for e in evs:
        body = {k: v for k, v in e.items() if k != 'next_action'}
        for x in re.findall(pat, json.dumps(body)):
            if lo <= int(x) <= hi:
                key = TEXT_NOT_SEED.get((e['event_id'], int(x)))
                hk = TEXT_IN_SHA.get((e['event_id'], int(x)))
                hv = str((e.get('metrics') or {}).get(hk, '')) if hk else ''
                if key is not None and (e.get('metrics') or {}).get(key) == int(x):
                    excused.append([e['event_id'], int(x), f'metrics.{key}'])
                elif hk and re.fullmatch(r'[0-9a-f]{64}', hv) and x in hv:
                    excused.append([e['event_id'], int(x), f'inside sha256 metrics.{hk}'])
                else:
                    txt.append((e['event_id'], int(x)))
    hits = [[f, v] for f, v in vals + rv if lo <= v <= hi]
    lh = [[i, v] for i, v in led if lo <= v <= hi]
    uo = [u for u in USED if u[0] <= hi and lo <= u[1]]
    return {'block': [lo, hi], 'n_block_value_hits': len(hits), 'block_value_hits': hits[:10],
            'ledger_seed_key_hits': lh, 'ledger_text_hits': txt[:10], 'ledger_text_not_seed': excused,
            'used_overlaps': uo, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'in_lane_a': LANE_A[0] <= lo and hi <= LANE_A[1],
            'free': not hits and not lh and not txt and not uo and LANE_A[0] <= lo and hi <= LANE_A[1]}


IDENTITY_KEYS = ('report', 'decisions', 'overrides', 'fatal', 'model_sha256', 'seed', 'cand', 'stage', 'difficulty',
                 'cap', 'h')


def identity_diff(prefix, ref_prefix):
    """Every M81 field of our episode vs the committed M81 CP3 file: json keys, trace rows, shield rows."""
    mine = json.loads(pathlib.Path(f'{prefix}.json').read_text())
    ref = json.loads(pathlib.Path(f'{ref_prefix}.json').read_text())
    diffs = [k for k in IDENTITY_KEYS if mine.get(k) != ref.get(k)]
    if read_gz(f'{prefix}.trace.jsonl.gz') != read_gz(f'{ref_prefix}.trace.jsonl.gz'):
        diffs.append('trace')
    if read_gz(f'{prefix}.shield.jsonl.gz') != read_gz(f'{ref_prefix}.shield.jsonl.gz'):
        diffs.append('shield_rows')
    return diffs


def m81_manifest_ok():
    import m81_tti_shield as m81
    bad = []
    for p, s in IDENTITY + [(p, s) for p in PARENTS for s in DEV]:
        for suf in ('.json', '.trace.jsonl.gz', '.shield.jsonl.gz'):
            rel = str(m81_prefix(p, s).relative_to(M81_DIR)) + suf
            if sha256(M81_DIR / rel) != m81.committed_sha(M81_DIR / 'SHA256SUMS', rel):
                bad.append(rel)
    return bad


def cmd_checks(a):
    """Step 0 (fail closed, <= 0.3M): pins, models, M81 manifests, seed scan, REF identity (3 dev episodes vs M81 CP3),
    ARM layer-off == REF, ARM pipelines 155990-155992 + replays, meter consistency."""
    import m81_tti_shield as m81
    check_pins()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'pins': PINS, 'poc_layer_sha256': sha256(HERE / 'poc_layer.py'),
           'driver_sha256': sha256(pathlib.Path(__file__)),
           'models_ok': {c: model_sha_ok(c) for c in E28R}, 'm81_manifest_bad': m81_manifest_ok(),
           'm81_h_star': json.loads((M81_DIR / 'cp1' / 'cp1.json').read_text())['h_star'],
           'seed_scan': seed_scan()}
    ok = (all(res['models_ok'].values()) and not res['m81_manifest_bad'] and res['m81_h_star'] == H
          and res['seed_scan']['free'])
    if not ok:
        (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
        sys.exit('step 0 preconditions failed')
    bud = m81.Budget(out / 'budget.json', CHECKS_LIMIT)
    specs = [('ref', cand_of(p), s, 'identity') for p, s in IDENTITY]
    specs += [('armoff', cand_of(LAYEROFF[0]), LAYEROFF[1], 'layeroff')]
    specs += [('arm', cand_of(p), s, 'pipeline') for p, s in PIPE.items()]
    errs = []
    for kind in ('identity', 'layeroff', 'pipeline'):
        errs += run_episodes(a, out / kind, bud, [(arm, c, s) for arm, c, s, k in specs if k == kind], kind)
    res['errors'] = errs
    res['identity'] = {f'{p}/{s}': identity_diff(_ep_prefix(out / 'identity', 'ref', cand_of(p), s), m81_prefix(p, s))
                       for p, s in IDENTITY}
    p, s = LAYEROFF
    res['layeroff'] = {f'{p}/{s}': identity_diff(_ep_prefix(out / 'layeroff', 'armoff', cand_of(p), s),
                                                 m81_prefix(p, s))}
    pipes, reps = {}, {}
    for p, s in PIPE.items():
        prefix = _ep_prefix(out / 'pipeline', 'arm', cand_of(p), s)
        e = summarize_episode(prefix)
        ly = e['layer']
        rp = out / 'replay' / f'{p}_{s}'
        if not pathlib.Path(f'{rp}.json').exists():
            if not bud.reserve(f'replay_{p}_{s}', e['decisions'] + EP_SLACK):
                errs.append('replay hard stop')
                continue
            rp.parent.mkdir(parents=True, exist_ok=True)
            rc, wall = m81._run(ME + ['replay', *_lib(a), '--episode-prefix', str(prefix), '--out-prefix', str(rp)],
                                f'{rp}.log')
            bud.settle(f'replay_{p}_{s}', e['decisions'], {'job': f'replay_{p}_{s}', 'rc': rc, 'wall_s': wall})
        rj = json.loads(pathlib.Path(f'{rp}.json').read_text()) if pathlib.Path(f'{rp}.json').exists() else {}
        reps[f'{p}/{s}'] = {k: rj.get(k) for k in ('pass', 'digest_equal', 'final_digest', 'steps', 'frames')}
        pc = Fraction(e['power_consistent'], e['power_eligible']) if e['power_eligible'] else None
        pipes[f'{p}/{s}'] = {
            'gate_true': ly['gate_true'], 'layer_changed': ly['layer_changed'], 'final_masked': ly['final_masked'],
            'guard_decisions': ly['guard_decisions'], 'shield_rows': e['shield_rows'], 'decisions': e['decisions'],
            'pickups': e['pickups'], 'lost': e['lost'], 'cleared': e['cleared'], 'genuine': e['genuine'],
            'deaths': e['deaths'], 'power_consistency': pc, 'power_eligible': e['power_eligible'],
            'impossible': e['impossible'], 'alive_above_poc': e['alive_above_poc'],
            'ok': (ly['gate_true'] > 0 and ly['layer_changed'] > 0 and ly['final_masked'] == 0
                   and e['shield_rows'] == ly['guard_decisions'] > 0 and bool(rj.get('pass'))
                   and pc is not None and pc >= Fraction(99, 100) and e['impossible'] == 0)}
    res['pipelines'], res['replays'] = pipes, reps
    bj = json.loads((out / 'budget.json').read_text())
    res['decisions'] = sum(bj['charged'].values())
    res['pass'] = (not errs and all(v == [] for v in res['identity'].values())
                   and all(v == [] for v in res['layeroff'].values()) and all(v['ok'] for v in pipes.values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'decisions', 'identity', 'layeroff', 'replays')}, default=str))
    return 0 if res['pass'] else 1


def _runner(a, cp):
    import m81_tti_shield as m81
    check_pins()
    if prereg_id() is None:
        sys.exit('M130 needs its preregistration in the ledger')
    if cp == 'cp2' and not cp2_open():
        sys.exit('M130 CP2 needs a committed CP1 measurement with an unambiguous pass')
    p = int(a.parent)
    if p not in PARENTS or int(a.hard_stop) > JOB_STOP:
        sys.exit('unknown lineage / per-job hard stop above the line')
    out = pathlib.Path(a.out_dir) / cp
    out.mkdir(parents=True, exist_ok=True)
    seeds = VAL if cp == 'cp1' else DEV
    bud = m81.Budget(out / f'budget_{p}.json', int(a.hard_stop))
    specs = [(arm, cand_of(p), s) for s in seeds for arm in ARMS]       # seed-major
    errs = run_episodes(a, out, bud, specs, cp)
    (pathlib.Path(a.out_dir) / f'{cp}_summary.json').write_text(json.dumps({'parent': p, 'errors': errs}) + '\n')
    return 1 if errs else 0


def cmd_collect(a):
    """Copy committed runner outputs (manifests checked) into the evidence dir, compute the checkpoint."""
    cp = a.cp
    res_root = RESULTS / JOBS[cp]
    out = pathlib.Path(a.out_dir) / cp
    charged, jobs, runners = {}, [], {}
    for d in sorted(res_root.iterdir()):
        for line in (d / 'SHA256SUMS').read_text().splitlines():
            hsh, _, rel = line.partition('  ')
            if sha256(d / rel) != hsh:
                sys.exit(f'manifest mismatch {d}/{rel}')
        src = d / cp
        for f in src.rglob('*'):
            if f.is_file() and not f.name.startswith('budget_'):
                dst = out / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for b in src.glob('budget_*.json'):
            m = json.loads(b.read_text())
            charged.update(m['charged'])
            jobs += m['jobs']
        rj = json.loads((d / 'runner_job.json').read_text())
        runners[d.name] = {'cpu': rj['cpu']['model_name'], 'run': rj['run'].get('GITHUB_RUN_ID'), 'rc': rj['rc'],
                           'wall_s': rj['wall_s']}
    (out / 'budget.json').write_text(json.dumps({'charged': charged, 'jobs': jobs, 'runners': runners}, indent=1,
                                                sort_keys=True) + '\n')
    res = compute(a.out_dir, cp)
    res['runners'] = runners
    (pathlib.Path(a.out_dir) / f'{cp}.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res.get(k) for k in ('verdict', 'decisions')}, default=str))
    return 0


def _load(out, seeds):
    eps = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for p in PARENTS:
            for s in seeds:
                prefix = _ep_prefix(out, arm, cand_of(p), s)
                if not pathlib.Path(f'{prefix}.json').exists():
                    return None
                eps[arm].append(summarize_episode(prefix))
    return eps


def compute(out_dir, cp):
    out = pathlib.Path(out_dir) / cp
    seeds = VAL if cp == 'cp1' else DEV
    eps = _load(out, seeds)
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    pooled = {arm: pool(eps[arm]) for arm in ARMS}
    lineage = {p: {arm: pool([e for e in eps[arm] if e['lineage'] == p]) for arm in ARMS} for p in PARENTS}
    bud = json.loads((out / 'budget.json').read_text()) if (out / 'budget.json').exists() else {'charged': {}}
    res = {'pooled': pooled, 'per_lineage': lineage, 'decisions': sum(bud['charged'].values()),
           'episodes': {arm: len(eps[arm]) for arm in ARMS},
           'non_genuine_clears': [[e['arm'], e['lineage'], e['seed'], e['genuine_failed']]
                                  for arm in ARMS for e in eps[arm] if e['cleared'] and not e['genuine']]}
    if cp == 'cp1':
        res['rule'] = cp1_rule(pooled['ref'], pooled['arm'])
    else:
        mism = []
        for e in eps['ref']:
            m81e = json.loads(pathlib.Path(f'{m81_prefix(e["lineage"], e["seed"])}.json').read_text())['report']
            if bool(m81e.get('cleared')) != e['cleared'] or int(m81e.get('deaths', 0)) != e['deaths']:
                mism.append([e['lineage'], e['seed']])
        low = lowest_clear(eps['arm'])
        rp = pathlib.Path(out_dir) / 'replay_cp2' / (f'{low[1]}_{low[0]}.json' if low else 'none.json')
        replay_ok = bool(low) and rp.exists() and json.loads(rp.read_text()).get('pass') is True
        res['ref_mismatch'] = mism
        res['lowest_arm_clear'] = low
        res['rule'] = cp2_rule(pooled['ref'], pooled['arm'],
                               {p: (lineage[p]['ref']['pickups'], lineage[p]['arm']['pickups']) for p in PARENTS},
                               not mism, replay_ok)
    res['verdict'] = res['rule']['verdict']
    return res


def cmd_replay_cp2(a):
    """Replay the lowest-seed ARM CP2 clear (ties: lowest lineage) open-loop (M97 replay child)."""
    import m81_tti_shield as m81
    out = pathlib.Path(a.out_dir)
    eps = _load(out / 'cp2', DEV)
    low = lowest_clear(eps['arm'])
    if low is None:
        sys.exit('no ARM clear to replay')
    s, p = low
    rp = out / 'replay_cp2' / f'{p}_{s}'
    rp.parent.mkdir(parents=True, exist_ok=True)
    rc, wall = m81._run(ME + ['replay', *_lib(a), '--episode-prefix', str(_ep_prefix(out / 'cp2', 'arm', cand_of(p), s)),
                              '--out-prefix', str(rp)], f'{rp}.log')
    print(json.dumps({'rc': rc, 'wall_s': wall, 'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())
                      if rc == 0 else None}, default=str))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'arm', 'kind', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('replay')
    for k in ('library', 'resource-path', 'episode-prefix', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for name in ('checks', 'replay-cp2'):
        s = sub.add_parser(name)
        s.add_argument('--library', required=True)
        s.add_argument('--resource-path', required=True)
        s.add_argument('--out-dir', default=str(OUT_DIR))
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    for name in ('m130-cp1', 'm130-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'parent', 'hard-stop'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('collect')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s = sub.add_parser('recompute')
    s.add_argument('--cp', choices=('cp1', 'cp2'), required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        print(json.dumps(compute(a.out_dir, a.cp), indent=1, sort_keys=True, default=str))
        return 0
    return {'episode': cmd_episode, 'replay': cmd_replay, 'checks': cmd_checks, 'replay-cp2': cmd_replay_cp2,
            'collect': cmd_collect, 'm130-cp1': lambda x: _runner(x, 'cp1'),
            'm130-cp2': lambda x: _runner(x, 'cp2')}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
