#!/usr/bin/env python3
"""M153 (LONG, lane B): teach the death-bomb to the policy itself -- TRAINING driver (evaluation: m153_learned_eval.py).

Brief claude/taisei-rsi-worker-brief-20261216-f.md, lane B 1 (supervisor Cycle 110).
H153: the M149 recipe with the M150 death-bomb rule active in the rollouts, and its Bombs as skill labels, gives a policy that survives and
clears more ALONE (no shield, no rule at test time) than the same training without it.

THIN WRAPPER over the pinned M149 driver (m149_long_scale.py dd48799c..., never edited) and through it the pinned m143 / m139 / m111 / m114 /
m106 phase process. One arm, DBT, three lineages: SHORT-143 -> indices 144..179 = M149 segment 1 byte for byte (schedule, caps, v1 fork in the
rollouts, torch seeds, the same rollout seeds 176000-178399 on purpose, aux windows 136..143). ONE change (install_db_rollout):
  DB RULE in the rollouts = `db_rule` taken from the source of the pinned m150_death_bomb.py (3cf50043...): player not alive AND death_timer > 0
  AND the native skill mask allows a Bomb AND no Bomb pending -> request a Bomb. It sits on the M98 BombGuard inside M106's rollout patch and is
  entered in the same request list, so the recipe stores and labels it exactly as the M98 rule's Bombs: executed skill 1, stored with its
  log-probability under the policy's masked skill distribution, aux skill label 1. The rule reads the agent's own observation only.
CTRL = SCALE-179 = M149's committed segment-1 models (no new training).
Read-only record per phase (<cdir>/db/phase<j>.json): window states [decision, timer frames, stock, Bomb allowed, pending, requested], the masked
P(Bomb) of the skill head there, and for every (would-be) request the stored log-probability against an independent recomputation.
Step 0 (`m153-checks`, before the preregistration): one window restore 136..143, then (a) identity = this child with the rule OFF on index 144
  == M149's committed phase 144 of the lineage made on the same CPU vendor (rollouts, labels, rows, all update statistics); (b) smoke = this
  child with the rule ON on the standing smoke seeds (S3 Hard, 16,384 decisions, never counted): >= 1 accepted death-bomb, labels = confirmed
  Bombs, stored log-probability = the executed skill's. (d) `label-reading`: how the recipe labels window states in M149 segment 1.
Modes: phase / restore (children), m153-checks, m153-train (runner), train-report, label-reading.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))

PINS = {'m149_long_scale.py': 'dd48799c47cc1584deed813622473b222ac905003239e217c92e85c5ca840acb',
        'm150_death_bomb.py': '3cf500432de11b6ae1fe5b895ef8094563ebd3373b2018c698e989972347bd6f'}
for _f, _h in PINS.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M153: the pinned {_f} differs')
import m149_long_scale as m149  # noqa: E402  (pinned; pins m143 and through it the recipe)

m143, m139 = m149.m143, m149.m139
TASK_ID, EXPERIMENT, PREREG_MARK = 'M153', 'E50teachdb', 'M153 preregistration'
OUT_DIR = HERE / 'evidence' / 'm153_teach_deathbomb_20261216'
RESULTS = m143.RESULTS
PARENTS = list(m143.PARENTS)
DBT = 'dbt'
START, LO, HI = 143, 144, 179
JOBS = {'checks': 'm153-step0-20261216', 'train': 'm153-train-20261216'}
CTRL_DIR = {p: m149.segment_dir(p, 1) for p in PARENTS}             # captured before any rebinding: M149's committed SCALE chains
CTRL_SHA = {48500: '9fba8f17647f3b03f6b799aa687a0135e8065ddf50df39e5e262d8e5f77b340c', 
            48600: '4eae00b7330d7dfe6bd727d49e8afb93ddfe32d21fb927d77ea6bd155db4c81f',
            48700: 'eb2532913f19855ad5db15babd83387db9d6b6027f89c3e0f6523ac37b560ab1'}
IDENTITY_BY_VENDOR = {'Intel': 48600, 'AMD': 48700}                 # lineage whose committed M149 phase 144 was made on that vendor
IDENTITY_INDEX = LO
SMOKE_STEPS = 16_384
CHECKS_STOP = 242_200                                               # 200,704 + 25,088 + 16,384 = 242,176
LOGP_TOL = 1e-4
DB_WINDOW = 12
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
_DB = {'enabled': True}


def pinned_function(path, name):
    """The named pure top-level function, compiled from the pinned file's own source (importing m150 would rebind the evaluation modules)."""
    src = pathlib.Path(path).read_text()
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            ns = {}
            exec(compile(ast.Module([n], []), str(path), 'exec'), ns)
            return ns[name]
    raise SystemExit(f'{path}: no function {name}')


db_rule = pinned_function(HERE / 'm150_death_bomb.py', 'db_rule')


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(x) for x in f if x.strip()]


def cand(p, arm=DBT):
    if arm != DBT:
        raise ValueError(arm)
    return f'm153_{arm}_of_{p}'


# ------------------------------------------------------------------ pure rules (tested)
def db_phase_check(rec, bomb_rec, labels, masks, steps, enabled):
    """One phase (pure): the requests are exactly the window decisions the rule selects; with the rule on every request is a label 1 and a Bomb
    the game accepted with the player alive afterwards and no death counted; with it off none is executed by it. Stored log-probabilities agree
    with the recomputation for the EXECUTED skill."""
    bombs = {int(b['step']): b for b in bomb_rec.get('bombs', [])}
    want = [w[0] for w in rec['window'] if w[3] and not w[4]]
    refused = []
    for i in rec['requests']:
        b = bombs.get(i)
        if not (b and int(b['bombs_used_delta']) > 0 and b['alive'] == [False, True] and steps[i]['post_alive']
                and int(steps[i]['post_deaths']) == int(steps[i]['pre_deaths'])):
            refused.append(i)
    lp = rec['logprob']
    diff = max((abs(x[1] - x[2]) for x in lp), default=0.0)
    r = {'window_states': len(rec['window']), 'window_allowed': sum(1 for w in rec['window'] if w[3]), 'requests': len(rec['requests']),
         'accepted': len(rec['requests']) - len(refused) if enabled else 0, 'refused': refused if enabled else [],
         'requests_ok': rec['requests'] == want and rec['enabled'] == bool(enabled) and rec['decisions'] == len(steps),
         'logprob_checked': len(lp), 'logprob_max_abs_diff': diff,
         'logprob_ok': [x[0] for x in lp] == rec['requests'] and diff <= LOGP_TOL
         and all(int(x[3]) == int(labels[x[0]]) for x in lp),
         'labels_ok': all(int(labels[i]) == int(enabled) and bool(masks[i][1]) for i in rec['requests'])}
    r['ok'] = bool(r['requests_ok'] and r['logprob_ok'] and r['labels_ok'] and not r['refused'])
    return r


def hits_of(bomb_rec):
    """[(hit decision, stock, saved)] of one phase: saved = a Bomb accepted while not alive within the native window."""
    out = []
    for q in bomb_rec.get('life_losses', []):
        i = int(q['step'])
        sv = any(i < int(b['step']) <= i + DB_WINDOW and not b['alive'][0] and b['alive'][1] and int(b['bombs_used_delta']) > 0
                 for b in bomb_rec.get('bombs', []))
        out.append((i, int(q['stock_before']), sv))
    return out


def common_prefix(mine, theirs, until):
    """Rows 0..until-1 equal (until None: all rows and the same length)."""
    n = until if until is not None else max(len(mine), len(theirs))
    return len(mine) >= n and len(theirs) >= n and mine[:n] == theirs[:n]


def train_part_ok(r):
    it, sm = r.get('identity_train') or {}, r.get('smoke') or {}
    return bool((r.get('window') or {}).get('ok') and r.get('same_vendor') is True and sorted(it) == [str(IDENTITY_INDEX)]
                and all(it[k].get(x) is True for k in it for x in m143.IDENT_KEYS + ('update_stats_identical', 'db_record_ok'))
                and sm.get('pass') is True and int(sm.get('db', {}).get('accepted', 0)) >= 1)


def checks_passed(out_dir=None):
    """Step 0 = checks/train (this file), checks/eval (m153_learned_eval.py), checks/label_reading.json."""
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    rec = {}
    for k in ('train', 'eval'):
        f = d / k / 'checks.json'
        if not f.exists():
            return False
        rec[k] = json.loads(f.read_text())
    return bool(train_part_ok(rec['train']) and rec['eval'].get('pass') is True and (d / 'label_reading.json').exists())


# ------------------------------------------------------------------ wiring
def wire():
    """M149's segment-1 wiring under M153's names; the recipe constants are M149's own."""
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, SCALE=DBT, cand=cand,
                     CAPS={m143.SHORT: m149.CAPS[m143.SHORT], DBT: dict(m149.CAPS['scale'])} if 'scale' in m149.CAPS else m149.CAPS,
                     JOBS={'checks': JOBS['checks'], 1: JOBS['train'], 2: 'm153-no-segment-2'}, ME=list(ME), checks_passed=checks_passed,
                     SMOKE_STEPS=SMOKE_STEPS).items():
        if not hasattr(m149, k):
            raise SystemExit(f'm149 has no {k}')
        setattr(m149, k, v)
    m = m149.wire(1)
    if (m.START, m.LO, m.HI) != (START, LO, HI):
        raise SystemExit('M153: unexpected segment')
    return m


def install_db_rollout(enabled, j, cdir):
    """Before M106's install106 runs in this phase process: BombGuard + the DB rule; a read-only check of the stored log-probabilities around
    torch_ppo.optimize. Returns (record, finish hook)."""
    import torch
    import tti_shield_bomb as tsb
    from native_rl import torch_ppo
    rec = {'enabled': bool(enabled), 'phase': j, 'decisions': 0, 'window': [], 'requests': [], 'p_bomb': [], 'logprob': []}
    prev = tsb.BombGuard

    class DeathBombGuard(prev):
        def __call__(self, obs, move):
            a = super().__call__(obs, move)
            st, i = self.state, self.state.decisions - 1
            rec['decisions'] += 1
            alive, timer = obs['skill_state'][0], obs['timing'][1]
            if not bool(alive) and float(timer) > 0:
                allowed = bool(torch_ppo.skill_action_mask(obs)[1])
                want = db_rule(alive, timer, allowed, st.pending)
                rec['window'].append([i, int(round(float(timer) * 120)), tsb.obs_stock(obs), int(allowed), int(bool(st.pending)), int(want)])
                if want:
                    rec['requests'].append(i)
                    if rec['enabled']:
                        st.pending = True
                        st.requests.append([i, tsb.obs_stock(obs), None])
            return a
    tsb.BombGuard = DeathBombGuard
    orig, seen = torch_ppo.optimize, {'n': 0}

    def optimize(model, optimizer, rollout, *args, **kw):
        n0, n = seen['n'], len(rollout['states'])
        ix = [w[0] - n0 for w in rec['window'] if w[3] and n0 <= w[0] < n0 + n]
        if ix:                                                      # batch >= 2 so that M106's batch-1 forward hook never sees it
            from native_rl.ppo_v2 import apply_movement_mask
            pad = ix + [ix[0]]
            with torch.no_grad():
                lg, sk, _ = model(torch.as_tensor([rollout['states'][i].tolist() for i in pad], dtype=torch.float32))
                lg = apply_movement_mask(lg, [rollout['movement_masks'][i] for i in pad])
                sk = torch_ppo.apply_skill_action_mask(sk, [rollout['skill_masks'][i] for i in pad])
                ml, sl = torch.log_softmax(lg, 1), torch.log_softmax(sk, 1)
            req = set(rec['requests'])
            for k, i in enumerate(ix):
                rec['p_bomb'].append([i + n0, float(sl[k, 1].exp())])
                if i + n0 in req:
                    mv, s = (int(x) for x in rollout['actions'][i])
                    rec['logprob'].append([i + n0, float(rollout['logprobs'][i]), float(ml[k, mv] + sl[k, s]), s])
        seen['n'] += n
        return orig(model, optimizer, rollout, *args, **kw)
    torch_ppo.optimize = optimize

    def finish():
        d = pathlib.Path(cdir) / 'db'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'phase{j}.json').write_text(json.dumps(rec, sort_keys=True) + '\n')
    return rec, finish


def cmd_phase(argv):
    """One M153 phase (144..179, after the preregistration), the step-0 smoke phase, or --identity (rule off, index 144)."""
    argv = list(argv)
    identity = '--identity' in argv
    j, p = (int(argv[argv.index(k) + 1]) for k in ('--phase', '--parent'))
    cdir = argv[argv.index('--cdir') + 1]
    wire()
    if not LO <= j <= HI or p not in PARENTS:
        sys.exit('M153 trains indices 144..179 of the three lineages')
    if identity:
        argv.remove('--identity')
        if j != IDENTITY_INDEX or p not in IDENTITY_BY_VENDOR.values() or '--smoke-stage' in argv:
            sys.exit('identity: index 144 of the IDENTITY_BY_VENDOR lineages only')
        argv[argv.index('--arm') + 1] = DBT
        m143.prereg_id, m143.checks_passed = (lambda events=None: 'checks'), (lambda out_dir=None: True)   # step 0 only, rule off
        _DB['enabled'] = False
    import m67_v4_demo_ppo as m67
    m106 = m139.m106mod()
    real = m106.install106

    def install106(arm, pp, jj, work, cd):
        _, finish = install_db_rollout(_DB['enabled'], jj, cd)
        r = real(arm, pp, jj, work, cd)
        m67.EXIT_HOOKS.append(finish)
        return r
    m106.install106 = install106
    if pathlib.Path(cdir, 'db', f'phase{j}.json').exists():
        sys.exit('phase already recorded')
    return m143.cmd_phase(argv)


# ------------------------------------------------------------------ step 0
def load_phase(c, j):
    import numpy as np
    z = np.load(c / 'skill' / f'phase{j}.labels.npz')
    return {'steps': read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), 'labels': z['skill'], 'masks': z['mask'],
            'bomb': json.loads((c / 'bomb' / f'phase{j}.json').read_text()), 'db': json.loads((c / 'db' / f'phase{j}.json').read_text())}


def cmd_checks(a):
    wire()
    m75 = m143.bind().apply87()
    m67, vendor = m75.m67, m149.vendor_of(m75.cpu_record()['model_name'])
    if vendor not in IDENTITY_BY_VENDOR:
        sys.exit(f'no committed M149 phase for this CPU vendor ({vendor})')
    p = IDENTITY_BY_VENDOR[vendor]
    out = pathlib.Path(a.out_dir) / 'checks' / 'train'
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, min(int(a.hard_stop), CHECKS_STOP))
    bud.write()
    R = m75.Run(a)
    made = json.loads((CTRL_DIR[p].parent / 'runner_job.json').read_text())['cpu']['model_name']
    rec = {'task': TASK_ID, 'part': 'train', 'cpu': m75.cpu_record(), 'lineage': p, 'committed_phase_cpu': made,
           'same_vendor': m149.vendor_of(made) == vendor, 'parent_gates': {str(q): m149.parent_model(q, 1)[1] for q in PARENTS},
           'pins': dict(PINS, **{f: m143.sha256(HERE / f) for f in m149.PIN_FILES}), 'driver_sha256': m143.sha256(__file__),
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')}}

    def done(ok, why=None):
        rec.update({'pass': bool(ok)}, **({'failed': why} if why else {}))
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        m139._wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('pass', 'failed', 'decisions', 'identity_train', 'smoke')}, default=str))
        return 0 if ok else 1
    names = [f'm153_identity_of_{p}', f'm153_smoke_of_{p}']
    ws = m143.prepare143(a, R, bud, p, rec, names)
    if ws is None:
        return done(False, 'window restore failed')
    m114, j = m143.wire114(DBT), IDENTITY_INDEX
    m114.hn_src, m114.ME = (lambda q: CTRL_DIR[q]), list(ME)
    cdir = out / 'identity_train' / names[0]
    scdir = out / 'smoke' / names[1]
    res = {}

    def run_identity():
        res['identity'] = m114.identity_phase(a, R, bud, out, p, j, ws[names[0]], cdir)

    def run_smoke():
        (s, d) = m149.SMOKES[0]
        cmd = m114._phase_cmd(a, p, LO, ws[names[1]], scdir, DBT, ['--smoke-stage', str(s), '--smoke-difficulty', str(d),
                                                                   '--smoke-steps', str(SMOKE_STEPS), '--smoke-warmup', '0'])
        res['rc'] = R.job(bud, 'smoke_s3h', SMOKE_STEPS, cmd, str(out / 'smoke_s3h.log'), 0)[0]
    m75._threads([(run_identity, ()), (run_smoke, ())])
    r = res['identity']
    theirs = m149.update_stats(CTRL_DIR[p] / 'train.jsonl', j)
    mine = m149.update_stats(cdir / 'train.jsonl', j) if (cdir / 'train.jsonl').exists() else None
    r.update(update_stats_identical=bool(theirs) and mine == theirs, updates_compared=len(theirs))
    if (cdir / 'db' / f'phase{j}.json').exists():
        x = load_phase(cdir, j)
        r['db'] = db_phase_check(x['db'], x['bomb'], x['labels'], x['masks'], x['steps'], False)
        r['db_record_ok'] = r['db']['ok']
    rec['identity_train'] = {str(j): r}
    ok = res.get('rc') == 0
    rec['smoke'] = dict(m149.smoke_result(scdir), rc=res.get('rc'))
    if ok:
        x = load_phase(scdir, LO)
        rec['smoke']['db'] = db_phase_check(x['db'], x['bomb'], x['labels'], x['masks'], x['steps'], True)
        rec['smoke']['hits'] = hits_of(x['bomb'])
        rec['smoke']['p_bomb_window'] = x['db']['p_bomb']
        rec['smoke']['logprob'] = x['db']['logprob']
        rec['smoke']['pass'] = bool(rec['smoke']['pass'] and rec['smoke']['db']['ok'])
    return done(ok and train_part_ok(rec))


def label_reading():
    """Step 0 (d): window states of M149 segment 1 = not alive with a Bomb allowed by the native mask (the mask is off during the respawn);
    how often the recipe's stored skill = label there is 0."""
    per = {}
    for p in PARENTS:
        n = lab0 = hits = stock = first0 = 0
        for j in range(LO, HI + 1):
            import numpy as np
            z = np.load(CTRL_DIR[p] / 'skill' / f'phase{j}.labels.npz')
            st = read_gz(CTRL_DIR[p] / 'steps' / f'phase{j}.steps.jsonl.gz')
            w = [i for i, s in enumerate(st) if not s['alive'] and z['mask'][i][1]]
            n += len(w)
            lab0 += sum(1 for i in w if int(z['skill'][i]) == 0)
            f = [i for i in w if i == 0 or st[i - 1]['alive']]
            first0 += sum(1 for i in f if int(z['skill'][i]) == 0)
            hh = hits_of(json.loads((CTRL_DIR[p] / 'bomb' / f'phase{j}.json').read_text()))
            hits, stock = hits + len(hh), stock + sum(1 for x in hh if x[1] > 0)
        per[str(p)] = {'window_states_bomb_allowed': n, 'label_0': lab0, 'share_label_0': lab0 / n if n else None, 'hits': hits,
                       'hits_with_stock': stock, 'first_decision_label_0': first0}
    t = {k: sum(v[k] for v in per.values()) for k in ('window_states_bomb_allowed', 'label_0', 'hits', 'hits_with_stock', 'first_decision_label_0')}
    t['share_label_0'] = t['label_0'] / t['window_states_bomb_allowed']
    return {'task': TASK_ID, 'source': 'M149 segment 1 (committed)', 'per_lineage': per, 'all': t}


# ------------------------------------------------------------------ worker side
def phase_stats(c, j, db=True):
    import numpy as np
    bomb = json.loads((c / 'bomb' / f'phase{j}.json').read_text())
    z = np.load(c / 'skill' / f'phase{j}.labels.npz')
    h = hits_of(bomb)
    r = {'sd': list(m149.scale_sd(j)), 'episodes': None, 'hits': len(h), 'hits_with_stock': sum(1 for x in h if x[1] > 0),
         'saved': sum(1 for x in h if x[2]), 'bombs_alive': sum(1 for b in bomb['bombs'] if b['alive'][0] and b['bombs_used_delta'] > 0),
         'bombs_window': sum(1 for b in bomb['bombs'] if not b['alive'][0] and b['bombs_used_delta'] > 0), 'label_1': int(z['skill'].sum())}
    f = c / 'db' / f'phase{j}.json'
    if db and f.exists():
        pb = [x[1] for x in json.loads(f.read_text())['p_bomb']]
        r['p_bomb_window'] = {'n': len(pb), 'mean': sum(pb) / len(pb) if pb else None, 'min': min(pb, default=None)}
    return r


def prefix_vs_ctrl(p, results=RESULTS):
    """Phase 144: rollout, labels rows and wall of both chains equal up to the first DB request (same CPU vendor only)."""
    c = m149.segment_dir(p, 1, results)
    cpu = [json.loads((d.parent / 'runner_job.json').read_text())['cpu']['model_name'] for d in (c, CTRL_DIR[p])]
    same = m149.vendor_of(cpu[0]) == m149.vendor_of(cpu[1])
    rq = json.loads((c / 'db' / f'phase{LO}.json').read_text())['requests']
    until = rq[0] if rq else None
    a, b = (read_gz(d / 'steps' / f'phase{LO}.steps.jsonl.gz') for d in (c, CTRL_DIR[p]))
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return {'cpu': cpu, 'same_vendor': same, 'first_request': until, 'first_difference': n, 'equal_up_to_request': common_prefix(a, b, until),
            'ok': common_prefix(a, b, until) if same else None}


def train_integrity(results=RESULTS):
    wire()
    m143.LATEH_SHA = {p: m149.parent_model(p, 1)[1] for p in PARENTS}
    per = {}
    for p in PARENTS:
        r = per[str(p)] = m143.lineage_report(p, DBT, results)
        c = m149.segment_dir(p, 1, results)
        r['progress'] = m149.progress(c, 1)
        r['progress_ctrl'] = m149.progress(CTRL_DIR[p], 1)
        chk, r['phase_stats'], r['phase_stats_ctrl'] = {}, {}, {}
        for j in range(LO, HI + 1):
            if not (c / 'db' / f'phase{j}.json').exists():
                continue
            x = load_phase(c, j)
            chk[str(j)] = db_phase_check(x['db'], x['bomb'], x['labels'], x['masks'], x['steps'], True)
            r['phase_stats'][str(j)], r['phase_stats_ctrl'][str(j)] = phase_stats(c, j), phase_stats(CTRL_DIR[p], j, False)
        r['db_check'] = chk
        r['db_ok'] = len(chk) == HI - LO + 1 and all(v['ok'] for v in chk.values())
        r['prefix_vs_ctrl'] = prefix_vs_ctrl(p, results)
        r['pass'] = bool(r['pass'] and r['db_ok'] and r['prefix_vs_ctrl']['ok'] is not False)
    return {'per_lineage': per, 'pass': all(r['pass'] for r in per.values()), 'decisions': sum(r['decisions'] for r in per.values())}


def dataset_card(results=RESULTS):
    wire()
    c = m149.dataset_card(1, results)
    c.update(name='M153 DBT continuation training rollouts and labels (death-bomb rule active in the rollouts)', task=TASK_ID, arm=DBT,
             created_by='lane B worker', source='GitHub-hosted runner jobs ' + JOBS['train'],
             seeds_note='the same rollout seeds and torch seeds as M149 segment 1 on purpose (matched control SCALE-179)',
             excluded='dev 42152-42167, the sealed range, M153 evaluation 187000-187499, pipelines 187980-187999')
    c['labels']['skill'] = ('1 on the M98 rule-Bomb decisions and on the death-bomb rule decisions (request AND Bomb valid under the native mask); '
                            'the DB decisions are listed in db/phase<j>.json')
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'phase':
        return cmd_phase(argv)
    if argv and argv[0] == 'restore':
        wire()
        if not START - 7 <= int(argv[argv.index('--phase') + 1]) <= START:
            sys.exit('M153 restores 136..143')
        return m143.wire114().cmd_restore(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m153-checks', 'm153-train'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--hard-stop', type=int, default=m149.TRAIN_JOB_STOP)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm153-train':
            s.add_argument('--parent', required=True)
            s.add_argument('--arm', choices=[DBT], default=DBT)
    for name in ('train-report', 'label-reading'):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.mode == 'm153-checks':
        return cmd_checks(a)
    if a.mode == 'm153-train':
        if a.hard_stop > m149.TRAIN_JOB_STOP:
            sys.exit('per-job hard stop above the line')
        wire()
        return m143.cmd_train(a)
    if a.mode == 'label-reading':
        r = label_reading()
        m139._wj(OUT_DIR / 'checks' / 'label_reading.json', r)
        print(json.dumps(r, indent=1))
        return 0
    r = train_integrity()
    m139._wj(OUT_DIR / 'train' / 'train.json', r)
    m139._wj(OUT_DIR / 'train' / 'DATASET_CARD.json', dataset_card())
    print(json.dumps({'pass': r['pass'], 'decisions': r['decisions'],
                      'per_lineage': {p: {**{k: v for k, v in x.items() if isinstance(v, (bool, int, float, str))},
                                          'prefix': x['prefix_vs_ctrl']} for p, x in r['per_lineage'].items()}}, indent=1))
    return 0 if r['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
