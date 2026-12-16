#!/usr/bin/env python3
"""M153 (LONG, lane B): learned-only evaluation of DBT-179 against SCALE-179 -- EVALUATION driver (training: m153_teach_deathbomb.py).

Brief claude/taisei-rsi-worker-brief-20261216-f.md, lane B 1 (supervisor Cycle 110).
Child = M111's validation child (m87.cmd_dev_episode: policy argmax, native wall mask, no shield, no rule; skill head unforced under the native
skill mask; M106's read-only val observer, M109's stage observer, M106's difficulty stamp), cap 20,000 on every row, plus two read-only layers:
M97's native observer (genuine-clear flags at the end of the episode) and a window recorder (hits, death-window decisions, accepted Bombs).
ARMS: ARM = DBT-179 (M153's index-179 models), REF = SCALE-179 (M149's committed index-179 models), three lineages, both played here.
ROWS: S1H, S2H, S3E, S3N, S3H. CP1 8 seeds x 3 lineages x 5 rows = 120 pairs; CP2 primary 16 seeds = 240 pairs (seeds in STAGES).
CRITERIA (brief, verbatim in substance). Value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the
mean-value ratio.
  CP1: PASS iff D >= +12 of 120 AND R >= 1.08 AND every clear genuine (self-continue). FALSIFIED (final) iff D <= +2 OR R < 1.02. Anything else ->
  stop this task. ARM recall < 0.5 -> said first (the skill was not learned).
  CP2 primary = final: SUPPORTED iff D >= +24 of 240 AND R >= 1.08 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear
  replays digest-equal. FALSIFIED iff D <= +5 OR R < 1.02. Else INDETERMINATE. Row claims: D >= 10 % of the row's pairs AND ratio >= 1.03.
RECALL = share of the hits with a Bomb allowed at some decision of the native death window at which the policy's own Bomb is accepted in it.
Step 0: pins; model gates; seed scan; identity = M106's committed learned-only episode (48600 index 80, S3E 136800) exact; SHORT-143 (48600) on one
pipeline seed per row + replay digest-equal.
Modes: episode / replay (children), step0, rescan, m153-cp1 / m153-cp2 (runner entries, --shard i), shard-stops, collect, recompute, seed-scan.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
import types
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import fresh_eval_common as fec  # noqa: E402
import m153_teach_deathbomb as tr  # noqa: E402

sha256, m139, m149 = fec.sha256, tr.m139, tr.m149
FEC_SHA256 = 'bd8d40e5'
TASK_ID, PREREG_MARK, CP1_MARK, AMEND_A_MARK = 'M153', tr.PREREG_MARK, 'M153 CP1', 'M153 Amendment A'
OUT_DIR, RESULTS, PARENTS = tr.OUT_DIR, tr.RESULTS, tr.PARENTS
ARM, REF, WHO = 'dbt179', 'scale179', ('scale179', 'dbt179')
CAP, EPW = 20_000, 20_015
SD = {'s1h': (1, 3), 's2h': (2, 3), 's3e': (3, 1), 's3n': (3, 2), 's3h': (3, 3)}
ROWS = tuple(SD)
BASE = {'s1h': 187000, 's2h': 187100, 's3e': 187200, 's3n': 187300, 's3h': 187400}
SEEDS = {'cp1': {g: list(range(b, b + 8)) for g, b in BASE.items()}, 'cp2': {g: list(range(b + 20, b + 36)) for g, b in BASE.items()}}
PIPE = {g: 187990 + i for i, g in enumerate(ROWS)}
SCAN_BLOCKS = ((187000, 187499), (187990, 187999))                  # 187980-187989 are M154's pipelines (brief)
LANE_B = (180000, 189999)
USED = [(104000, 109999), (120000, 181999), (183000, 186999), (42152, 42167), (43000, 43099)]
SEALED = range(43000, 43100)
P0 = 48600
IDENT_CAND, IDENT = 'm106_bomb80_of_48600', ('s3e', 136800)
IDENT_DIR = RESULTS / 'm106-cp1-20261211' / 'cp1-48600' / 'm106_bomb_of_48600' / 'val_phase80' / 'unforced' / 's3e' / 's3_136800'
SHARDS = {'cp1': 6, 'cp2': 12}
JOBS = {'cp1': 'm153-cp1-20261216', 'cp2': 'm153-cp2-20261216'}
CHECKS_LIMIT = 225_000                                              # 20,015 identity + 5 x (20,015 + 20,015)
BUDGET, TOTAL_HARD_STOP = 17_000_000, 20_000_000
CP2_RESERVE = 96 * 20_015 + 48 * 30_015 + 5 * EPW                 # secondary (96 episodes at 20k, 48 at 30k) + five replays
CP1_D, CP1_R, CP1_FALS_D, FALS_R = 12, Fraction(108, 100), 2, Fraction(102, 100)
CP2_D, CP2_R, CP2_FALS_D = 24, Fraction(108, 100), 5
ROW_SHARE, ROW_R, RECALL_MIN = Fraction(1, 10), Fraction(103, 100), Fraction(1, 2)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
KEEP = ('report.jsonl.gz', 'tti.jsonl.gz', 'skill.json', 'stage.json', 'difficulty.json', 'fatal.json', 'm97obs.json', 'win.json')
DROP = ('trace.jsonl.gz', 'obs.jsonl.gz', 'lasers.jsonl.gz', 'm56obs.jsonl.gz', 'm56meta.json', 'tsr')


def check_pins():
    if not sha256(HERE / 'fresh_eval_common.py').startswith(FEC_SHA256):
        raise SystemExit('M153: the pinned fresh_eval_common.py differs')


check_pins()
read_gz, _wj = tr.read_gz, m139._wj


# ------------------------------------------------------------------ candidates and gates (tested)
def cand(p, who):
    return f'm153_{who}_of_{p}'


def parse(c):
    if c == IDENT_CAND:
        return 'ident', 48600
    for w in WHO + ('short143',):
        if c.startswith(f'm153_{w}_of_') and int(c.split('_')[-1]) in PARENTS:
            return w, int(c.split('_')[-1])
    raise ValueError(f'not an M153 candidate: {c}')


def arm_model(p, results=RESULTS):
    """DBT-179 from the committed training outputs."""
    return pathlib.Path(results) / tr.JOBS['train'] / f'train-dbt-{p}' / tr.cand(p) / 'cp1_model_phase179.pt'


def model_path(c):
    w, p = parse(c)
    if w == 'ident':
        return IDENT_DIR.parents[3] / 'cp1_model_phase80.pt'
    if w == 'short143':
        return m149.short_dir(p) / 'cp1_model_phase143.pt'
    return tr.CTRL_DIR[p] / 'cp1_model_phase179.pt' if w == REF else arm_model(p)


def committed_model_sha(c):
    """file == state == runner manifest; SCALE-179 and SHORT-143 also == the pinned sha; DBT-179 also needs the passing integrity report."""
    w, p = parse(c)
    h = m149._gated_sha(model_path(c), {'ident': 80, 'short143': 143}.get(w, 179))
    if h is None or sha256(model_path(c)) != h or (w == REF and h != tr.CTRL_SHA[p]) or (w == 'short143' and h != m149.SHORT_SHA[p]):
        return None
    return None if w == ARM and not training_passed() else h


def training_passed():
    f = OUT_DIR / 'train' / 'train.json'
    return f.exists() and json.loads(f.read_text()).get('pass') is True


def _events():
    return m139._ledger_events()


def prereg_id(events):
    return next((e['event_id'] for e in events if e.get('kind') == 'experiment_plan'
                 and str(e.get('intervention', '')).startswith(PREREG_MARK)), None)


def cp2_open(events):
    """The first M153 CP1 measurement event is 'succeeded' with metrics.cp1_unambiguous true, or is followed by an 'M153 Amendment A' citing it."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CP1_MARK) and m.get('checkpoint') == 'CP1':
            return (e.get('status') == 'succeeded' and m.get('cp1_unambiguous') is True) or any(
                x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(AMEND_A_MARK)
                and e['event_id'] in x.get('parent_ids', []) for x in events[i + 1:])
    return False


def seed_allowed(c, g, seed, mode, events=None):
    w, p = parse(c)
    if int(seed) in SEALED or g not in ROWS:
        return False
    if mode == 'identity':
        return w == 'ident' and (g, int(seed)) == IDENT
    if mode == 'pipeline':
        return w == 'short143' and p == P0 and int(seed) == PIPE[g]
    if mode != 'run' or w not in WHO:
        return False
    evs = _events() if events is None else events
    if prereg_id(evs) is None:
        return False
    return int(seed) in SEEDS['cp1'][g] or (int(seed) in SEEDS['cp2'][g] and cp2_open(evs))


# ------------------------------------------------------------------ pure rules (tested)
def value(rep):
    return CAP if rep.get('cleared') else int(rep['alive_frames'])


def measures(v, c, rows=ROWS):
    """v[row][who] = values, c[row][who] = genuine clears -> D, R, per row."""
    per = {g: {'clears': {w: int(c[g][w]) for w in WHO}, 'D': int(c[g][ARM]) - int(c[g][REF]), 'pairs': len(v[g][ARM]),
               'mean_value': {w: float(fec.mean(v[g][w])) for w in WHO}, 'ratio': fec.mean(v[g][ARM]) / fec.mean(v[g][REF])} for g in rows}
    return {'D': sum(x['D'] for x in per.values()), 'R': fec.mean(x['ratio'] for x in per.values()), 'per_row': per}


def cp1_rule(v, c, all_genuine, integrity=True):
    m = measures(v, c)
    if not (all_genuine and integrity):
        o = 'INTEGRITY_STOP'
    elif m['D'] <= CP1_FALS_D or m['R'] < FALS_R:
        o = 'FALSIFIED'
    else:
        o = 'PASS' if m['D'] >= CP1_D and m['R'] >= CP1_R else 'BORDERLINE'
    return {**m, 'verdict': o, 'self_continue': o == 'PASS', 'all_reported_clears_genuine': bool(all_genuine), 'integrity_ok': bool(integrity),
            'thresholds': {'D': CP1_D, 'R': CP1_R, 'falsified': f'D <= {CP1_FALS_D} or R < {float(FALS_R)}'}}


def cp2_rule(v, c, all_genuine, replays_ok, integrity=True):
    m = measures(v, c)
    cond = {'D': m['D'] >= CP2_D, 'R': m['R'] >= CP2_R, 'all_clears_genuine': bool(all_genuine), 'lowest_clear_replays': bool(replays_ok),
            'integrity': bool(integrity)}
    o = 'FALSIFIED' if m['D'] <= CP2_FALS_D or m['R'] < FALS_R else 'SUPPORTED' if all(cond.values()) else 'INDETERMINATE'
    claims = {g: x['D'] >= ROW_SHARE * x['pairs'] and x['ratio'] >= ROW_R for g, x in m['per_row'].items()}
    return {**m, 'conditions': cond, 'verdict': o, 'row_claims': claims,
            'thresholds': {'D': CP2_D, 'R': CP2_R, 'falsified': f'D <= {CP2_FALS_D} or R < {float(FALS_R)}'}}


def window_anatomy(win):
    """Pure. Per hit: was a Bomb allowed at some decision of its death window, and was a Bomb of the policy accepted there (stock falls, alive
    afterwards)? win = {'hits': [[decision, stock]], 'window': [[decision, timer, stock, allowed, skill]], 'bombs': [...]}."""
    out, hits = [], [h[0] for h in win['hits']]
    for n, (i, stock) in enumerate(win['hits']):
        end = min([i + tr.DB_WINDOW] + [x - 1 for x in hits[n + 1:]])
        w = [x for x in win['window'] if i < x[0] <= end]
        b = [x for x in win['bombs'] if i < x['step'] <= end and not x['alive'][0] and x['alive'][1] and x['delta'] > 0]
        out.append({'decision': i, 'stock': stock, 'allowed': any(x[3] for x in w), 'requests': sum(1 for x in w if x[4] == 1), 'saved': bool(b)})
    return out


def recall(anatomies):
    a = [h for x in anatomies for h in x if h['allowed']]
    k = sum(1 for h in a if h['saved'])
    return {'hits': sum(len(x) for x in anatomies), 'hits_bomb_allowed': len(a), 'saved': k, 'recall': k / len(a) if a else None}


def paired(v_arm, v_ref):
    """Seed-paired clears: {key: bool} -> (ARM only, REF only, both)."""
    k = sorted(v_arm)
    if k != sorted(v_ref):
        raise ValueError('unpaired')
    return (sum(1 for x in k if v_arm[x] and not v_ref[x]), sum(1 for x in k if v_ref[x] and not v_arm[x]),
            sum(1 for x in k if v_arm[x] and v_ref[x]))


# ------------------------------------------------------------------ queue and budget (tested)
def run_specs(cp):
    """Seed-major [(row, cand, stage, diff, seed, dev, worst)]; the order rotates with the seed index."""
    per = [(g, w, p) for p in PARENTS for g in ROWS for w in WHO]
    out = []
    for i in range(len(SEEDS[cp]['s1h'])):
        for k in range(len(per)):
            g, w, p = per[(7 * i + k) % len(per)]
            out.append((g, cand(p, w), *SD[g], SEEDS[cp][g][i], False, EPW))
    return out


def shard_worst(cp, i):
    return sum(s[-1] for s in fec.shard_of(run_specs(cp), i, SHARDS[cp]))


def shard_stops(cp, used):
    reserve = CP2_RESERVE if cp == 'cp2' else 0
    share = (TOTAL_HARD_STOP - int(used) - reserve) // SHARDS[cp]
    stops = {i: min(shard_worst(cp, i), share) for i in range(SHARDS[cp])}
    return {'ok': share > 0, 'stops': stops, 'used': int(used), 'reserve': reserve, 'total_if_all_stop': int(used) + sum(stops.values()) + reserve}


def seed_scan():
    r = {f'{lo}-{hi}': fec.seed_scan((lo, hi), LANE_B, USED, TASK_ID, _events()) for lo, hi in SCAN_BLOCKS}
    return {'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ children
def install_window_recorder(prefix):
    """Read-only, innermost but one: hits, death-window decisions (not alive, death timer > 0), Bomb requests with their native outcome."""
    import m106_learned_bomb  # noqa: F401  (path)
    import tti_shield_bomb as tsb
    from native_rl import torch_ppo
    rec = {'decisions': 0, 'hits': [], 'window': [], 'bombs': []}

    class Win(torch_ppo.TaiseiEnv):
        def reset(self, *args, **kw):
            out = super().reset(*args, **kw)
            self._win_obs = out[0]
            return out

        def step(self, action):
            o, i = self._win_obs, rec['decisions']
            skill = int(action[1]) if isinstance(action, (tuple, list)) else 0
            alive, timer = bool(o['skill_state'][0]), float(o['timing'][1])
            if not alive and timer > 0:
                rec['window'].append([i, int(round(timer * 120)), tsb.obs_stock(o), int(bool(torch_ppo.skill_action_mask(o)[1])), skill])
            out = super().step(action)
            info = out[4]
            if skill == 1:
                rec['bombs'].append({'step': i, 'before': info.get('bombs_before'), 'after': info.get('bombs_after'),
                                     'delta': int(info.get('bombs_used_delta', 0)),
                                     'alive': [bool(info.get('player_alive_before')), bool(info.get('player_alive_after'))]})
            if info.get('player_alive_before') and not info.get('player_alive_after'):
                rec['hits'].append([i, info.get('bombs_before')])
            rec['decisions'] += 1
            self._win_obs = out[0]
            return out

        def __exit__(self, *exc):
            pathlib.Path(f'{prefix}.win.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
            return super().__exit__(*exc)
    torch_ppo.TaiseiEnv = Win


def _child_args(argv):
    ap = argparse.ArgumentParser()
    for k in ('library', 'resource-path', 'out-prefix'):
        ap.add_argument(f'--{k}', required=True)
    if argv[0] == 'replay':
        ap.add_argument('--episode-prefix', required=True)
    else:
        for k in ('cand', 'row', 'model-sha256'):
            ap.add_argument(f'--{k}', required=True)
        ap.add_argument('--seed', type=int, required=True)
        ap.add_argument('--set', choices=['run', 'pipeline', 'identity'], default='run')
    return ap.parse_args(argv[1:])


def cmd_episode(argv):
    """M111's val child (the same calls in the same order) with M153's gates and two read-only layers."""
    a = _child_args(argv)
    if not seed_allowed(a.cand, a.row, a.seed, a.set):
        sys.exit('M153 episode: candidate / row / seed / gate refused')
    h, mf = committed_model_sha(a.cand), model_path(a.cand)
    if h is None or h != a.model_sha256:
        sys.exit('M153 episode: model gate failed')
    (stage, d), p, who = SD[a.row], parse(a.cand)[1], 'late'
    m111 = m139.m111mod()
    m106, m109, m87 = m111.m106mod(), m111.m109mod(), m111.bind()
    m87.prereg_id = m87.addendum_id = lambda: TASK_ID               # M153's own gate is seed_allowed above
    m87.ARMS, m87.CP2_BLOCKS, m87.DEV_SEEDS = (who,), {who: (a.row,)}, [a.seed]
    m87.DEV87, m87.CP2_CAP = {a.row: (stage, d, [a.seed])}, CAP
    m87.index71_model = lambda q, arm, results=None: (mf, h)
    pathlib.Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    m106.install_val_observer(a.out_prefix, 'unforced')
    m109.install_stage_observer(a.out_prefix, stage)
    from native_rl import torch_ppo
    torch_ppo.TaiseiEnv = m111_m97().make_obs_class(torch_ppo.TaiseiEnv, f'{a.out_prefix}.m97obs.json')
    install_window_recorder(a.out_prefix)
    import m56_normal_gate as m56
    m56._stamp_report = m106.stamp_report
    return m87.cmd_dev_episode(['dev-episode', '--library', a.library, '--resource-path', a.resource_path, '--model', str(mf), '--model-sha256', h,
                                '--parent', str(p), '--arm', who, '--block', a.row, '--seed', str(a.seed), '--out-prefix', a.out_prefix])


def m111_m97():
    import m110_hn_bomb as m110
    return m110.m97mod()


def cmd_replay(argv):
    """Open-loop replay of one M153 learned-only episode: fresh process, executed (movement, skill) of the tti rows, native digest compared."""
    a = _child_args(argv)
    pre = pathlib.Path(a.episode_prefix)
    ep = json.loads(pathlib.Path(f'{pre}.json').read_text())
    rows = read_gz(f'{pre}.tti.jsonl.gz')
    if len(rows) > EPW:
        sys.exit('replay longer than its limit')
    from native_rl.env import EnvConfig, REWARD_PRESETS, TaiseiEnv
    out = pathlib.Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    cls = m111_m97().make_obs_class(TaiseiEnv, f'{out}.m97obs.json')
    cfg = EnvConfig(library_path=a.library, resource_path=a.resource_path, stage_id=ep['stage'], difficulty=ep['difficulty'], practice=False,
                    max_frames=CAP, **REWARD_PRESETS['v2.1'])
    steps, info, obs = 0, {}, {}
    with cls(cfg) as env:
        env.reset(seed=int(ep['seed']))
        for r in rows:
            obs, _, term, trunc, info = env.step((int(r[1]), int(r[2])))
            steps += 1
            if term or trunc:
                break
        deaths = int(obs['deaths'])
    rep = ep['report']
    res = {'episode': str(pre), 'decisions': steps, 'final_digest': str(int(info['digest'])), 'committed_digest': str(rep['digest']),
           'frames': int(info['frames']), 'deaths': deaths, 'won': bool(info.get('won'))}
    res['digest_equal'] = res['final_digest'] == res['committed_digest']
    res['pass'] = bool(res['digest_equal'] and steps == len(rows) and res['frames'] == int(rep['frames']) and deaths == int(rep['deaths'])
                       and res['won'] == bool(rep['cleared']))
    _wj(f'{out}.json', res)
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ runner
def assemble(prefix, c, g, seed, model_sha):
    """<prefix>.json = everything the rules need from one finished episode; the bulky trace / observer logs are dropped (the executed actions are
    in the tti rows, M97's native end state in m97obs)."""
    import m110_hn_bomb as m110
    pre = str(prefix)
    rep = read_gz(f'{pre}.report.jsonl.gz')[0]
    j = {k: json.loads(pathlib.Path(f'{pre}.{k}.json').read_text()) for k in ('skill', 'stage', 'difficulty', 'fatal', 'm97obs', 'win')}
    tti = read_gz(f'{pre}.tti.jsonl.gz')
    stage, d = SD[g]
    gen, failed = m110.genuine_learned(rep, j['m97obs'], d, CAP)
    an = window_anatomy(j['win'])
    ok = len(tti) == int(rep['frames']) == j['win']['decisions'] and j['stage']['stage_ids'] == [stage] \
        and j['difficulty']['reported_difficulty_values'] == [d] and int(rep['seed']) == int(seed)
    if not ok:
        raise RuntimeError(f'episode record integrity failure: {pre}')
    acc = [b for b in j['win']['bombs'] if b['delta'] > 0]
    pb = {r[0]: r[6] for r in tti}
    ep = {'task': TASK_ID, 'cand': c, 'row': g, 'stage': stage, 'difficulty': d, 'seed': int(seed), 'cap': CAP, 'model_sha256': model_sha,
          'decisions': len(tti), 'report': rep, 'value': value(rep), 'cleared': bool(rep['cleared']), 'genuine': bool(gen),
          'genuine_failed_checks': failed if rep['cleared'] else [], 'window_anatomy': an,
          'bombs_accepted_alive': sum(1 for b in acc if b['alive'][0]), 'bombs_accepted_window': sum(1 for b in acc if not b['alive'][0]),
          'bombs_refused': sum(1 for b in j['win']['bombs'] if b['delta'] <= 0),
          'p_bomb_window': [pb[x[0]] for x in j['win']['window'] if x[3]],
          'boss': {k: j['m97obs'].get(k) for k in ('boss_first_active_frame', 'boss_max_phase_index')}}
    pathlib.Path(f'{pre}.json').write_text(json.dumps(ep, sort_keys=True) + '\n')
    for s in DROP:
        pathlib.Path(f'{pre}.{s}').unlink(missing_ok=True)
    return ep


def episode_cmd(lib, res, c, g, seed, prefix, mode='run'):
    return ME + ['episode', '--library', lib, '--resource-path', res, '--cand', c, '--row', g, '--seed', str(seed), '--model-sha256',
                 str(committed_model_sha(c)), '--out-prefix', str(prefix), '--set', mode]


def shim(mode='run'):
    """The helper object fec.run_shard / fec.Checks expect (M81's Budget / pool / process runner), with this driver's episode command."""
    import m81_tti_shield as m81
    import m93_shield_sweep as m93
    of = {sd: g for g, sd in SD.items()}

    def cmd(a, c, st, d, x, arm, prefix, dev=False):
        return episode_cmd(a.library, a.resource_path, c, of[(st, d)], x, prefix, mode)

    def run(c, log):
        rc, wall = m81._run(c, log)
        if rc == 0 and c[2] == 'episode':
            k = {x: c[c.index(x) + 1] for x in ('--out-prefix', '--cand', '--row', '--seed', '--model-sha256')}
            try:
                assemble(k['--out-prefix'], k['--cand'], k['--row'], int(k['--seed']), k['--model-sha256'])
            except Exception as e:                                  # fail closed: counts as a failed episode
                with open(log, 'a') as f:
                    f.write(f'\nassemble: {e!r}\n')
                rc = 97
        return rc, wall
    return types.SimpleNamespace(Budget=m81.Budget, pool_run=m81.pool_run, _run=run, m85_cpu=m93.m85_cpu, episode_cmd=cmd)


def cmd_runner(a, cp):
    evs = _events()
    if prereg_id(evs) is None or not tr.checks_passed() or not training_passed():
        sys.exit('M153 needs its preregistration, passing step-0 checks and a passing training report')
    if cp == 'cp2' and not cp2_open(evs):
        sys.exit('M153 CP2 needs an unambiguous M153 CP1 event (or Amendment A)')
    if any(committed_model_sha(cand(p, w)) is None for p in PARENTS for w in WHO):
        sys.exit('model not committed')
    if int(a.hard_stop) > shard_worst(cp, a.shard):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, shim(), fec.shard_of(run_specs(cp), a.shard, SHARDS[cp]), cp, int(a.shard), arm='learned')


# ------------------------------------------------------------------ worker side
def load(out_dir, cp):
    """{(row, who, lineage, seed): episode}; every episode of the design must be there with the committed model."""
    out = {}
    for g in ROWS:
        for w in WHO:
            for p in PARENTS:
                c = cand(p, w)
                for s in SEEDS[cp][g]:
                    f = pathlib.Path(out_dir) / cp / g / c / 'learned' / f'{s}.json'
                    if not f.exists():
                        raise SystemExit(f'INCOMPLETE: {f} missing')
                    e = json.loads(f.read_text())
                    if (e['cand'], e['row'], e['seed'], e['cap'], e['model_sha256']) != (c, g, s, CAP, committed_model_sha(c)):
                        raise SystemExit(f'episode record mismatch {f}')
                    out[(g, w, p, s)] = dict(e, prefix=str(f)[:-5])
    return out


def describe(eps):
    an = [e['window_anatomy'] for e in eps]
    n = len(eps)
    real = [h for x in an for h in x if not h['saved']]
    pb = [x for e in eps for x in e['p_bomb_window']]
    return {'episodes': n, 'clears': sum(e['cleared'] and e['genuine'] for e in eps), 'mean_value': sum(e['value'] for e in eps) / n,
            'mean_alive': sum(int(e['report']['alive_frames']) for e in eps) / n, 'deaths': sum(int(e['report']['deaths']) for e in eps),
            **recall(an), 'real_life_losses': len(real), 'real_losses_with_stock': sum(1 for h in real if h['stock'] > 0),
            'bombs_alive_per_episode': sum(e['bombs_accepted_alive'] for e in eps) / n,
            'bombs_window_per_episode': sum(e['bombs_accepted_window'] for e in eps) / n, 'bombs_refused': sum(e['bombs_refused'] for e in eps),
            'mean_p_bomb_window': sum(pb) / len(pb) if pb else None}


def compute(out_dir, cp, replays=None):
    eps = load(out_dir, cp)
    v = {g: {w: [eps[(g, w, p, s)]['value'] for p in PARENTS for s in SEEDS[cp][g]] for w in WHO} for g in ROWS}
    won = {g: {w: {(p, s): eps[(g, w, p, s)]['cleared'] and eps[(g, w, p, s)]['genuine'] for p in PARENTS for s in SEEDS[cp][g]}
               for w in WHO} for g in ROWS}
    c = {g: {w: sum(won[g][w].values()) for w in WHO} for g in ROWS}
    gen = all(e['genuine'] for e in eps.values() if e['cleared'])
    r = cp1_rule(v, c, gen) if cp == 'cp1' else cp2_rule(v, c, gen, bool(replays is not None and all(x['pass'] for x in replays.values())))
    r.update(task=TASK_ID, checkpoint=cp.upper(), episodes=len(eps), decisions=sum(e['decisions'] for e in eps.values()),
             recall={w: recall([e['window_anatomy'] for k, e in eps.items() if k[1] == w]) for w in WHO},
             recall_by_lineage={w: {str(p): recall([e['window_anatomy'] for k, e in eps.items() if k[1] == w and k[2] == p]) for p in PARENTS}
                                for w in WHO},
             paired={g: paired(won[g][ARM], won[g][REF]) for g in ROWS},
             clears_by_lineage={g: {w: {str(p): sum(won[g][w][(p, s)] for s in SEEDS[cp][g]) for p in PARENTS} for w in WHO} for g in ROWS},
             description={g: {w: describe([e for k, e in eps.items() if k[0] == g and k[1] == w]) for w in WHO} for g in ROWS},
             not_genuine=[list(k) for k, e in eps.items() if e['cleared'] and not e['genuine']])
    x = r['recall'][ARM]['recall']
    r['skill_learned'] = None if x is None else x >= RECALL_MIN
    return r, eps


def lowest_clears(eps):
    out = {}
    for g in ROWS:
        k = sorted((s, p) for (gg, w, p, s), e in eps.items() if gg == g and w == ARM and e['cleared'] and e['genuine'])
        if k:
            out[g] = eps[(g, ARM, k[0][1], k[0][0])]['prefix']
    return out


def replay(lib, res, pre, out):
    import m81_tti_shield as m81
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rc, _ = m81._run(ME + ['replay', '--library', lib, '--resource-path', res, '--episode-prefix', str(pre), '--out-prefix', str(out)], f'{out}.log')
    if rc != 0:
        return {'pass': False, 'rc': rc, 'decisions': EPW}
    pathlib.Path(f'{out}.log').unlink(missing_ok=True)
    return json.loads(pathlib.Path(f'{out}.json').read_text())


def jsonable(x):
    return json.loads(json.dumps(x, default=lambda y: float(y) if isinstance(y, Fraction) else str(y)))


def cmd_collect(a):
    cp, d = a.cp, OUT_DIR
    res_root = RESULTS / JOBS[cp]
    fec.collect_outputs(res_root, cp, d / cp)
    _, eps = compute(d, cp)
    reps = None
    if cp == 'cp2':
        reps = {g: replay(a.library, a.resource_path, pre, d / 'replays' / g) for g, pre in lowest_clears(eps).items()}
        _wj(d / 'replays.json', reps)
    r, _ = compute(d, cp, reps)
    _wj(d / f'{cp}.json', jsonable(r))
    print(json.dumps(jsonable({k: r[k] for k in ('verdict', 'D', 'R', 'recall', 'per_row', 'paired', 'not_genuine', 'decisions')}), indent=1))


def cmd_recompute(a):
    reps = json.loads((OUT_DIR / 'replays.json').read_text()) if a.cp == 'cp2' else None
    same = jsonable(compute(OUT_DIR, a.cp, reps)[0]) == json.loads((OUT_DIR / f'{a.cp}.json').read_text())
    print(json.dumps({'recompute_equal': same}))
    return 0 if same else 1


def step0_pass(rec):
    return bool(not rec['errors'] and rec['seed_scan']['free'] and all(rec['models'].values())
                and all(rec['identity'][x] for x in ('report_equal', 'rows_equal', 'skill_summary_equal'))
                and sorted(rec['pipelines']) == sorted(ROWS) and all(x['replay'] for x in rec['pipelines'].values()))


def cmd_step0(a):
    out = OUT_DIR / 'checks' / 'eval'
    work = pathlib.Path(a.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'task': TASK_ID, 'part': 'eval', 'driver_sha256': sha256(__file__), 'training_driver_sha256': sha256(tr.__file__),
           'library_sha256': sha256(a.library), 'fresh_eval_common_sha256': sha256(HERE / 'fresh_eval_common.py'),
           'models': {cand(p, w): committed_model_sha(cand(p, w)) for p in PARENTS for w in (REF, 'short143')}, 'seed_scan': seed_scan()}
    sh = {m: shim(m) for m in ('identity', 'pipeline')}
    k = fec.Checks(sh['identity'], out / 'budget.json', CHECKS_LIMIT)
    g, s = IDENT
    pre = work / 'identity' / g / str(s)
    k.run('identity', episode_cmd(a.library, a.resource_path, IDENT_CAND, g, s, pre, 'identity'), pre, EPW)
    mine, th = json.loads(pathlib.Path(f'{pre}.json').read_text()), read_gz(f'{IDENT_DIR}.report.jsonl.gz')[0]
    rec['identity'] = {'episode': str(IDENT_DIR.relative_to(HERE)), 'report_equal': mine['report'] == th,
                       'rows_equal': read_gz(f'{pre}.tti.jsonl.gz') == read_gz(f'{IDENT_DIR}.tti.jsonl.gz'),
                       'skill_summary_equal': json.loads(pathlib.Path(f'{pre}.skill.json').read_text()) == json.loads(
                           pathlib.Path(f'{IDENT_DIR}.skill.json').read_text())}
    rec['pipelines'] = {}

    def one(g):
        c = cand(P0, 'short143')
        pr = out / 'pipeline' / g / str(PIPE[g])
        k.run(f'pipeline_{g}', episode_cmd(a.library, a.resource_path, c, g, PIPE[g], pr, 'pipeline'), pr, EPW)
        e = json.loads(pathlib.Path(f'{pr}.json').read_text())
        rp = out / 'pipeline' / g / f'{PIPE[g]}_replay'
        k.run(f'replay_{g}', ME + ['replay', '--library', a.library, '--resource-path', a.resource_path, '--episode-prefix', str(pr),
                                   '--out-prefix', str(rp)], rp, EPW)
        rec['pipelines'][g] = {'seed': PIPE[g], 'cleared': e['cleared'], 'genuine': e['genuine'], 'decisions': e['decisions'],
                               'deaths': int(e['report']['deaths']), 'recall': recall([e['window_anatomy']]),
                               'replay': json.loads(pathlib.Path(f'{rp}.json').read_text())['pass']}
    errs = sh['pipeline'].pool_run([lambda g=g: one(g) for g in ROWS], a.nproc)
    rec['errors'] = [str(e) for e in errs]
    rec['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    rec['pass'] = step0_pass(rec)
    _wj(out / 'checks.json', rec)
    print(json.dumps({x: rec[x] for x in ('pass', 'identity', 'pipelines', 'errors', 'decisions')}, indent=1), rec['seed_scan']['free'])
    return 0 if rec['pass'] else 1


def cmd_rescan(_):
    """Step 0 again, seed scan only (the first scan block wrongly held M154's pipeline seeds); episodes and replays are not repeated."""
    f = OUT_DIR / 'checks' / 'eval' / 'checks.json'
    rec = json.loads(f.read_text())
    if not rec['seed_scan']['free']:
        rec['first_seed_scan'] = rec['seed_scan']
    rec['episodes_played_with_driver_sha256'] = rec.get('episodes_played_with_driver_sha256', rec['driver_sha256'])
    rec.update(seed_scan=seed_scan(), driver_sha256=sha256(__file__))
    rec['pass'] = step0_pass(rec)
    _wj(f, rec)
    print(json.dumps({'free': rec['seed_scan']['free'], 'pass': rec['pass'], 'decisions': rec['decisions']}))
    return 0 if rec['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return cmd_replay(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m153-cp1', 'm153-cp2'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--hard-stop', type=int, required=True)
    for name in ('step0', 'rescan', 'collect', 'recompute', 'shard-stops', 'seed-scan'):
        s = sub.add_parser(name)
        if name in ('step0', 'collect'):
            s.add_argument('--library', required=True)
            s.add_argument('--resource-path', required=True)
        if name == 'step0':
            s.add_argument('--work-dir', required=True)
            s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        if name in ('collect', 'recompute', 'shard-stops'):
            s.add_argument('--cp', choices=['cp1', 'cp2'], required=True)
        if name == 'shard-stops':
            s.add_argument('--used', type=int, required=True)
    a = ap.parse_args(argv)
    if a.mode in ('m153-cp1', 'm153-cp2'):
        return cmd_runner(a, a.mode[-3:])
    if a.mode == 'step0':
        return cmd_step0(a)
    if a.mode == 'rescan':
        return cmd_rescan(a)
    if a.mode == 'collect':
        return cmd_collect(a)
    if a.mode == 'recompute':
        return cmd_recompute(a)
    print(json.dumps(shard_stops(a.cp, a.used) if a.mode == 'shard-stops' else seed_scan(), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
