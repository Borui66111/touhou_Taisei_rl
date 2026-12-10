#!/usr/bin/env python3
"""M94 (lane A): S30F vs S30 confirmation on fresh seeds -- decision-time only, no training, no shield-code change.

Brief claude/taisei-rsi-worker-brief-20261210-e.md task M94 (rank 1, lane A; supervisor Cycle 60). H94: the
least-bad fallback (S30F) raises COMBO Stage 1 Hard survival and clears over the M81 rule (S30) on unseen seeds,
without hurting Normal.

Thin wrapper around the pinned, byte-identical research/rsi/m93_shield_sweep.py (sha256 M93_SHA below; its own pins
tti_shield 1ceaa6d4..., m81_tti_shield ac5913c9..., m56_normal_gate 7cfff759..., tti_shield_ext 4690b012...,
m85_combo_shield 656c17a5... are checked in every episode child by m93.check_pin). Only a seed / arm configuration
is set on the m93 module (TASK_ID, PREREG_MARK, ARMS, VAL, BLOCK, CHECK_SEED, ME, seed_allowed): the episode child
(m93.cmd_episode), the guards (S30 = m81.ShieldGuard(h = 30) unchanged; S30F = m93.ExtGuard ->
tti_shield_ext.shield_action_ext(h = 30, fallback = True)), the per-arm stats (m93.arm_stats), the report
(m93._report), the episode scheduler (m93.run_episodes) and the manifest-checked collect (m93.cmd_collect) are M93's
committed code.

Policy (both arms): M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated against M75's SHA256SUMS), the
M85 / M89 / M93 COMBO harness, every episode under M56's difficulty observer (fails closed at reset and every step).
Seeds (lane A, scanned before the preregistration; no dev seed, no sealed seed): Stage 1 Hard 134000-134015, Stage 3
Easy 134100-134115 (each x 3 lineages = 48 episodes per arm per stage), Stage 1 Normal guard 134200-134203 (12 per
arm); pipeline check seed 134250 (Hard). Paired: both arms play every seed. 20k cap; value20 = 20,000 if cleared else
alive frames (QA-15); 10k-truncated reports use m87.value10 (frames >= 10,000 -> 10,000).

Single checkpoint = final (preregistered, verbatim from the brief):
  SUPPORTED iff S30F Hard clears >= S30's + 6 (of 48) AND S30F Hard 20k mean >= 1.08 x S30's AND S30F Normal clears
  >= S30's - 1 AND Bombs 0 (all M94 episodes, both arms) AND S30F override rate <= 15 % of alive decisions (all its
  M94 episodes). FALSIFIED iff S30F Hard 20k mean < 1.00 x S30's OR S30F Hard clears <= S30's. Else INDETERMINATE.
  Secondary (decides the default shield only): S30F becomes the default iff H94 SUPPORTED AND S30F S3 Easy 20k mean
  >= 1.00 x S30's.
Budget: <= 2.8M expected; hard stop 3.5M = checks 0.1M + final 3.4M (3 jobs x 1,133,333).

Modes: episode (child), checks, m94-run (runner entry: one lineage per job, both arms in the job = same CPU),
collect, recompute.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m93_shield_sweep as m93  # noqa: E402  (pinned, unchanged)

M93_SHA = '3e2b8383c7fe181eac410b2d10fa4d1bda43e3bbf2dfe2a1b6415e9430e24d56'
TASK_ID = 'M94'
PREREG_MARK = 'M94 preregistration'
OUT_DIR = HERE / 'evidence' / 'm94_s30f_confirm_20261210'
RESULTS = HERE / 'fanout' / 'results'
CANDS = m93.CANDS
ARMS = ('s30', 's30f')
EASY, NORMAL, HARD = m93.EASY, m93.NORMAL, m93.HARD
VAL = {'s1h': (1, HARD, list(range(134000, 134016))),
       's3e': (3, EASY, list(range(134100, 134116))),
       's1n': (1, NORMAL, list(range(134200, 134204)))}
GROUPS = ('s1h', 's3e', 's1n')
CHECK_SEED = 134250
M95_RESERVED = [(134300, 134307), (134350, 134350)]      # scanned now, used only by M95 after its own prereg
BLOCK = (134000, 134399)
CP = 'final'
CHECKS_LIMIT, RUN_HARD_STOP, M94_HARD_STOP = 100_000, 3_400_000, 3_500_000
CLEAR_MARGIN, HARD_RATIO, OVERRIDE_MAX = 6, Fraction(108, 100), Fraction(15, 100)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def check_m93():
    if m93.sha256(HERE / 'm93_shield_sweep.py') != M93_SHA:
        raise SystemExit('m93_shield_sweep.py changed (pinned for M94)')


def seed_allowed(a):
    """M94 children: val seeds only after the M94 preregistration; identity = M93's identity episode (S30 only);
    check = the M94 pipeline seed only; never dev, never sealed."""
    seed = int(a.seed)
    if seed in m93.SEALED or a.dev:
        return False
    if a.identity:
        return (a.cand, int(a.stage), int(a.difficulty), seed) == m93.IDENTITY and a.arm == 's30'
    if a.check:
        return seed == CHECK_SEED
    for st, diff, seeds in VAL.values():
        if (int(a.stage), int(a.difficulty)) == (st, diff) and seed in seeds:
            return m93.prereg_id() is not None
    return False


def apply():
    """Seed / arm configuration on the pinned m93 module (no code change)."""
    check_m93()
    m93.TASK_ID, m93.PREREG_MARK, m93.ARMS, m93.CHALLENGERS = TASK_ID, PREREG_MARK, ARMS, ('s30f',)
    m93.VAL, m93.BLOCK, m93.CHECK_SEED, m93.ME = VAL, BLOCK, CHECK_SEED, ME
    m93.seed_allowed = seed_allowed
    m93.cp1_compute = m93.cp2_compute = final_compute   # m93.cmd_collect computes via these (cp name 'final')


# ------------------------------------------------------------------ pure rules (tested)
def rule94(st):
    """st[arm] = m93.arm_stats(...) with groups s1h / s3e / s1n for arms s30 / s30f."""
    r, f = st['s30'], st['s30f']
    hr, hf = r['s1h'], f['s1h']
    bombs_all = r['bombs'] + f['bombs']
    c = {'hard_clears': hf['clears'] >= hr['clears'] + CLEAR_MARGIN,
         'hard_mean': hf['mean_value20'] >= HARD_RATIO * hr['mean_value20'],
         'normal': f['s1n']['clears'] >= r['s1n']['clears'] - 1,
         'bombs': bombs_all == 0,
         'override': f['override_rate'] is not None and f['override_rate'] <= OVERRIDE_MAX}
    falsified = {'hard_mean_below_s30': hf['mean_value20'] < hr['mean_value20'],
                 'hard_clears_not_above_s30': hf['clears'] <= hr['clears']}
    if all(c.values()):
        v = 'SUPPORTED'
    elif any(falsified.values()):
        v = 'FALSIFIED'
    else:
        v = 'INDETERMINATE'
    s3_ok = f['s3e']['mean_value20'] >= r['s3e']['mean_value20']
    return {'verdict': v, 'conditions': c, 'falsifiers': falsified, 'bombs_all': bombs_all,
            'hard_clears': {'s30': hr['clears'], 's30f': hf['clears']},
            'hard_ratio': hf['mean_value20'] / hr['mean_value20'] if hr['mean_value20'] else None,
            's3_ratio': f['s3e']['mean_value20'] / r['s3e']['mean_value20'] if r['s3e']['mean_value20'] else None,
            's3_secondary_ok': s3_ok, 'default_shield': 's30f' if v == 'SUPPORTED' and s3_ok else 's30'}


def paired(eps):
    """Per group, per (lineage, seed): S30F vs S30 value20 sign count and clear pairs (report only)."""
    out = {}
    for g in GROUPS:
        a = {(e['cand'], e['seed']): e for e in eps['s30'][g]}
        b = {(e['cand'], e['seed']): e for e in eps['s30f'][g]}
        win = sum(1 for k in a if b[k]['value20'] > a[k]['value20'])
        loss = sum(1 for k in a if b[k]['value20'] < a[k]['value20'])
        cl = lambda e: bool(e['report'].get('cleared'))   # noqa: E731
        out[g] = {'pairs': len(a), 's30f_higher': win, 's30f_lower': loss, 'ties': len(a) - win - loss,
                  'clear_only_s30f': sum(1 for k in a if cl(b[k]) and not cl(a[k])),
                  'clear_only_s30': sum(1 for k in a if cl(a[k]) and not cl(b[k])),
                  'clear_both': sum(1 for k in a if cl(a[k]) and cl(b[k]))}
    return out


def per_lineage(eps):
    return {arm: {g: {c: {'clears': sum(1 for e in eps[arm][g] if e['cand'] == c and e['report'].get('cleared')),
                          'mean_value20': Fraction(sum(e['value20'] for e in eps[arm][g] if e['cand'] == c),
                                                   max(1, sum(1 for e in eps[arm][g] if e['cand'] == c)))}
                      for c in CANDS} for g in GROUPS} for arm in ARMS}


# ------------------------------------------------------------------ runner / collect
def specs(cand):
    """Hard and S3 Easy interleaved per seed index, both arms side by side (Hard first = primary); Normal last."""
    s = []
    for i in range(16):
        for g in ('s1h', 's3e'):
            st, diff, seeds = VAL[g]
            s += [(g, cand, st, diff, seeds[i], arm, False) for arm in ARMS]
    st, diff, seeds = VAL['s1n']
    s += [('s1n', cand, st, diff, x, arm, False) for x in seeds for arm in ARMS]
    return s


def cmd_run(a):
    if m93.prereg_id() is None:
        sys.exit('M94 runs need the M94 preregistration in the ledger')
    if a.cand not in CANDS:
        sys.exit('unknown lineage')
    out = pathlib.Path(a.out_dir) / CP
    out.mkdir(parents=True, exist_ok=True)
    bud = m93.Budget(out / f'budget_{a.cand}.json', RUN_HARD_STOP // 3)
    errs = m93.run_episodes(a, out, bud, specs(a.cand))
    (pathlib.Path(a.out_dir) / f'{CP}_summary.json').write_text(json.dumps({'cand': a.cand, 'errors': errs}) + '\n')
    return 1 if errs else 0


def final_compute(out_dir=OUT_DIR):
    out = pathlib.Path(out_dir) / CP
    eps = m93._collect_eps(out, GROUPS, ARMS, lambda g: VAL[g][2])
    if eps is None:
        return {'verdict': 'INCOMPLETE'}
    st = {arm: m93.arm_stats(eps[arm]) for arm in ARMS}
    rule = rule94(st)
    return {'verdict': rule['verdict'], 'rule': rule, 'stats': st, 'paired': paired(eps),
            'per_lineage': per_lineage(eps), 'report': {arm: m93._report(eps[arm]) for arm in ARMS},
            'decisions': m93._budget(out)}


# ------------------------------------------------------------------ checks (before the preregistration)
def used_ranges():
    return m93.used_ranges() + [(133000, 133299)]


def seed_scan94():
    import m64_e29_normal_ppo as m64
    import m72_s1_pickup_ppo as m72
    vals, files = m72.evidence_seed_values(skip_prefix='m94_')
    rv, rf = m72.evidence_seed_values(root=RESULTS, skip_prefix='m94-')
    led = [(e['event_id'], v) for e in m93._events() for v in m64._seed_values(e)]
    res = {}
    for b in [(min(v[2]), max(v[2])) for v in VAL.values()] + [(CHECK_SEED, CHECK_SEED)] + M95_RESERVED:
        hits = [[f, v] for f, v in vals + rv if b[0] <= v <= b[1]]
        lh = [[i, v] for i, v in led if b[0] <= v <= b[1]]
        uo = [u for u in used_ranges() if u[0] <= b[1] and b[0] <= u[1]]
        res[f'{b[0]}-{b[1]}'] = {'evidence_overlaps': len(hits), 'first': hits[:5], 'ledger_seed_key_hits': lh[:5],
                                  'used_or_forbidden_overlaps': uo,
                                  'in_lane_a': any(lo <= b[0] and b[1] <= hi for lo, hi in m93.LANE_A),
                                  'free': not hits and not lh and not uo}
    return {'blocks': res, 'files_scanned': files + rf, 'seed_integers_scanned': len(vals) + len(rv),
            'free': all(v['free'] and v['in_lane_a'] for v in res.values())}


def cmd_checks(a):
    """Local, before the preregistration, fail closed: m93 sha pin + M93 pins; models; seed scan; fixture (M93's
    fixture check unchanged); identity = M93's identity episode re-simulated through this wrapper (S30, M85 CP1 COMBO
    episode m75_arm_of_48600 / S3 Easy / 108000, Intel); one pipeline episode per arm on 134250 (Hard, 48500)."""
    m93.check_pin()
    out = pathlib.Path(a.out_dir) / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    res = {'m93_sha256': m93.sha256(HERE / 'm93_shield_sweep.py'), 'm93_pinned': M93_SHA, 'pins': m93.pins(),
           'seed_scan': seed_scan94(), 'fixture': m93.fixture_check(),
           'models': {c: {'sha256': m93.sha256(m93.model_path(c)), 'committed': m93.committed_model_sha(c)}
                      for c in CANDS}}
    res['models_ok'] = all(v['sha256'] == v['committed'] for v in res['models'].values())
    bud = m93.Budget(out / 'budget.json', CHECKS_LIMIT)
    cand, st, diff, seed = m93.IDENTITY

    def episode(key, cmd, prefix):
        if pathlib.Path(f'{prefix}.json').exists():
            return
        if not bud.reserve(key, m93.CAP + m93.EP_SLACK):
            raise RuntimeError(f'checks hard stop at {key}')
        prefix.parent.mkdir(parents=True, exist_ok=True)
        rc, wall = m93._run(cmd, f'{prefix}.log')
        used = json.loads(pathlib.Path(f'{prefix}.json').read_text())['decisions'] if rc == 0 else m93.CAP + m93.EP_SLACK
        bud.settle(key, used, {'job': key, 'rc': rc, 'wall_s': wall})
        if rc != 0:
            raise RuntimeError(f'{key} rc {rc}')
    ip = out / 'identity' / str(seed)
    jobs = [lambda: episode('identity', m93.episode_cmd(a, cand, st, diff, seed, 's30', ip, identity=True), ip)]
    for arm in ARMS:
        p = out / 'pipeline' / arm / str(CHECK_SEED)
        jobs.append(lambda arm=arm, p=p: episode(f'pipe_{arm}', m93.episode_cmd(a, CANDS[0], 1, HARD, CHECK_SEED, arm,
                                                                               p, check=True), p))
    errs = m93.pool_run(jobs, a.nproc)
    ref = m93.M85_DIR / 'cp1' / 's3' / cand / 'combo' / str(seed)
    ident = {'error': 'missing'}
    if pathlib.Path(f'{ip}.json').exists():
        mine, theirs = json.loads(pathlib.Path(f'{ip}.json').read_text()), json.loads(pathlib.Path(f'{ref}.json').read_text())
        ident = {'report_identical': mine['report'] == theirs['report'],
                 'trace_identical': m93.read_gz(f'{ip}.trace.jsonl.gz') == m93.read_gz(f'{ref}.trace.jsonl.gz'),
                 'shield_identical': m93.read_gz(f'{ip}.shield.jsonl.gz') == m93.read_gz(f'{ref}.shield.jsonl.gz'),
                 'decisions': mine['decisions'], 'digest': mine['report'].get('digest'), 'task_field': mine['task']}
        ident['pass'] = all(ident[k] for k in ('report_identical', 'trace_identical', 'shield_identical'))
    pipe = {}
    for arm in ARMS:
        f = out / 'pipeline' / arm / f'{CHECK_SEED}.json'
        if f.exists():
            e = json.loads(f.read_text())
            pipe[arm] = {'difficulty_values': e['difficulty_values'], 'decisions': e['decisions'],
                         'cleared': e['report'].get('cleared'), 'deaths': e['report']['deaths'],
                         'overrides': e['overrides'], 'fallbacks': e['fallbacks'], 'guard_rows': e['guard_rows'],
                         'bombs': e['bombs'], 'value20': e['value20'], 'task': e['task']}
    res.update(identity=ident, pipeline=pipe, errors=errs, cpu=m93.m85_cpu(),
               decisions=sum(json.loads((out / 'budget.json').read_text())['charged'].values()))
    res['pass'] = bool(res['m93_sha256'] == M93_SHA and res['models_ok'] and res['seed_scan']['free']
                       and res['fixture']['pass'] and ident.get('pass') and not errs and len(pipe) == 2
                       and all(p['difficulty_values'] == [HARD] and p['guard_rows']['inconsistent'] == 0
                               and p['bombs'] == 0 and p['task'] == TASK_ID for p in pipe.values()))
    (out / 'checks.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({k: res[k] for k in ('pass', 'identity', 'pipeline', 'decisions', 'models_ok')}, indent=1,
                     default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    apply()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('episode')
    for k in ('library', 'resource-path', 'cand', 'model', 'arm', 'out-prefix'):
        s.add_argument(f'--{k}', required=True)
    for k in ('stage', 'difficulty', 'seed'):
        s.add_argument(f'--{k}', type=int, required=True)
    for k in ('dev', 'identity', 'check'):
        s.add_argument(f'--{k}', action='store_true')
    s = sub.add_parser('m94-run')
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir', 'cand'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    s = sub.add_parser('checks')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    s = sub.add_parser('collect')
    s.add_argument('--job-id', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--results-dir', default=str(RESULTS))
    s = sub.add_parser('recompute')
    s.add_argument('--out-dir', default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.mode == 'recompute':
        p = pathlib.Path(a.out_dir) / CP / f'{CP}.json'
        new = json.loads(json.dumps(final_compute(a.out_dir), sort_keys=True, default=str))
        old = json.loads(p.read_text()) if p.exists() else {}
        print(json.dumps({'final_reproduced': new.get('rule') == old.get('rule')
                          and new.get('verdict') == old.get('verdict'), 'verdict': new.get('verdict')}))
        return 0
    if a.mode == 'collect':
        a.cp = CP
        return m93.cmd_collect(a)
    if a.mode == 'm94-run':
        return cmd_run(a)
    return {'episode': m93.cmd_episode, 'checks': cmd_checks}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
