#!/usr/bin/env python3
"""M183 checkpoint reports: integrity of every training phase from the committed runner files, the averaged model AVG-287, the DATASET_CARD, report-only statistics.
Written before any M183 training number was read. Nothing is played here except `audit` (M157's digest-checked replay of one phase per lineage: 255 / 259 / 260).

s1 = after a planned first segment (base safem251 only), cp0 = after index 287. INTEGRITY ONLY, no result gate: the conditions of M180's report (m180_report.check_phase,
used unchanged with this round's caps and block): steps length and episode structure, schedule, cap, seeds in the lineage's block and never twice, labels, death-bomb,
swept / own / safe / skip records and the base's own records (killers179, or inputs175 + m180); of a job: SHA256SUMS, window digest-equal and every window phase at its own cap,
decisions within the stop; of a chain: first parent = X's pinned sha, every link gated, last model sha = state = manifest.
LABELS: the strict check (labels = confirmed Bombs) is always reported (`strict_labels_ok`); a label that meets the narrow held-key rule (m179_held_key.py: <= 10 labels,
<= 2 phases per lineage) passes. PREREGISTERED for M183 from the start (brief), so no amendment event is needed.
AVG-287 is exported at cp0 (evidence/.../train/avg/avg287_of_<p>.pt), only if every lineage passes.
Usage: m183_report.py s1 | cp0 [--no-write]     m183_report.py audit --library .. --resource-path .. --work-dir ..
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import m183_long_round as t  # noqa: E402
import m180_report as r180  # noqa: E402  (its functions; its own names are not used)
import m179_held_key as hk  # noqa: E402
import m183_avg as avg  # noqa: E402

RESULTS, PARENTS, OUT_DIR, PHASE = t.RESULTS, t.PARENTS, t.OUT_DIR, t.PHASE
JOBS = [t.JOBS['train'], t.JOBS['seg2']]                                        # in order; a wall-stop continuation is inserted here (disclosed)
KINDS = {'late251': tuple(k for k in r180.KINDS if k not in ('inputs175', 'm180')), 'safem251': r180.KINDS}
rj, manifest = r180.rj, r180.manifest


def goal_of(name):
    return {'s1': t.X()['seg1_end'], 'cp0': t.HI}[name]


def held_labels_ok(phases, held):
    """Pure. phases = {j: conditions}: a lineage inside the held-key rule passes the label condition; outside it nothing changes."""
    return {j: dict(x, labels=bool(x['labels'] or held['ok'])) for j, x in phases.items()}


def killer_split(c, j):
    """Base late251: hits before / from frame 10,000 by killer from the read-only record."""
    import m179_late_caps as m179
    k = rj(c / 'killers179' / f'phase{j}.json')
    s = m179.late_split(t.read_gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), k['hits'])
    return k['ok'], {q: {'rows': x['decisions'], 'alive': x['alive'], 'hits': x['hits'], 'killers': x['killers']} for q, x in s.items()}


def lineage(d, p, goal, results=RESULTS, jobs=None):
    import m115_late_combo as m115
    cand, js, base = t.cand(p), r180.job_dirs(p, goal, results, jobs or JOBS), t._CFG['base']
    if not js:
        return {'pass': False, 'missing': True}, {}
    run = [rj(x / 'train' / f'runner_safe_{p}.json') for x in js]
    c, block = js[-1] / cand, (t.BLOCK183[p], t.BLOCK183[p] + t.WIDTH183 - 1)
    last = int(run[-1]['chain']['last_completed_index'])
    r = {'jobs': [x.parent.name for x in js], 'rc': [rj(x / 'runner_job.json')['rc'] for x in js], 'cpu': [rj(x / 'runner_job.json')['cpu']['model_name'] for x in js],
         'runs': [rj(x / 'runner_job.json')['run']['GITHUB_RUN_ID'] for x in js], 'wall_s': [x['wall_s'] for x in run], 'last_completed_index': last,
         'decisions': sum(int(x['decisions']) for x in run), 'links': [r180.link_ok(a, b, p, cand) for a, b in zip(js, js[1:])]}
    phases, eps, stats = {}, {}, {}
    for j in range(t.LO, min(goal, last) + 1):
        phases[j], eps[j], stats[j] = r180.check_phase(d, c, p, j, t.CAPS, block, KINDS[base])
        if base == 'late251':
            phases[j]['killers179'], s = killer_split(c, j)
            stats[j].update(s)
    held = hk.held_lineage({j: hk.load_phase(c, j, stats[j]['label_check']) for j in phases})
    r.update(strict_labels_ok=all(x['labels'] for x in phases.values()), held_key=held)
    phases = held_labels_ok(phases, held)
    seeds = [e for v in eps.values() for e, _ in v]
    tag = 'cp1' if last == t.HI else 'resume'
    mf, st = c / f'{tag}_model_phase{last}.pt', rj(c / f'{tag}_state_phase{last}.json')
    r['conditions'] = {'complete': last >= goal, 'manifests': all(not m115.check_manifest(x) for x in js), 'windows': all((x.get('window') or {}).get('ok') for x in run),
                       'window_caps': all(x.get('window_caps') is True for x in run), 'first_parent': run[0]['parent']['sha256'] == t._CFG['sha'][p], 'links': all(x['ok'] for x in r['links']),
                       'stops': all(int(x['decisions']) <= t.seg_stop(t.START, t.X()['seg1_end']) for x in run), 'phases': len(phases) == goal - t.LO + 1 and all(all(v.values()) for v in phases.values()),
                       'seeds_once': len(seeds) == len(set(seeds)), 'saved_weights': goal < t.HI or all(avg.weights_file(c, j).exists() for j in avg.PHASES),
                       'model_sha': hashlib.sha256(mf.read_bytes()).hexdigest() == st['model_sha256'] == manifest(js[-1]).get(f'{cand}/{mf.name}')}
    r.update(failed_phases={str(j): [k for k, v in x.items() if not v] for j, x in phases.items() if not all(x.values())}, episodes=len(seeds), seeds=[min(seeds), max(seeds)] if seeds else None,
             model_sha256=st['model_sha256'], chain_dir=str(c.relative_to(HERE)) if c.is_relative_to(HERE) else str(c))
    return dict(r, **{'pass': all(r['conditions'].values())}), stats


def by_blocks(stats, goal):
    """Report only. Per 12 phases: pooled hits, unsafe shares, hits before / from frame 10,000."""
    out = {}
    for lo in range(t.LO, goal + 1, 12):
        js = range(lo, min(lo + 11, goal) + 1)
        xs = [stats[p][j] for p in stats for j in js if j in stats[p]]
        al, n = sum(x['alive'] for x in xs), sum(x['counting'] for x in xs)
        out[f'{js[0]}-{js[-1]}'] = {'phases': len(xs), 'alive': al, 'hits': sum(x['hits'] for x in xs), 'hits_per_1000': 1000 * sum(x['hits'] for x in xs) / al,
                                    'unsafe_drawn': sum(x['unsafe_drawn'] * x['counting'] for x in xs) / n, 'unsafe_greedy': sum(x['unsafe_greedy'] * x['counting'] for x in xs) / n,
                                    'early': r180.pool_side([x['early'] for x in xs]), 'late': r180.pool_side([x['late'] for x in xs])}
    return out


def audit_ok():
    a = {str(p): rj(f) if (f := OUT_DIR / 'train' / 'audit' / f'{p}.json').exists() else {'pass': False, 'missing': True} for p in PARENTS}
    c = {} if t._CFG['base'] == 'late251' else rj(f) if (f := OUT_DIR / 'train' / 'audit' / 'inputs175_compare.json').exists() else {str(p): False for p in PARENTS}
    return {'per_lineage': {p: x.get('pass') for p, x in a.items()}, 'phases': {str(p): j for p, j in t.AUDIT.items()}, 'new_inputs_equal': c,
            'pass': all(x.get('pass') is True for x in a.values()) and all(c.values())}


def clean(per):
    """The lineages without a held-key label in the base's training and in this one."""
    return [p for p in PARENTS if p not in base_held() and (per[str(p)].get('held_key') or {}).get('held_key_labels') == 0]


def base_held():
    if t._CFG['base'] == 'late251':
        return list(t.X()['held'])                                              # 48500: T-20261128-602 / 603
    c = rj(HERE / 'evidence' / 'm180_moving_labels_20261221' / 'train' / 'train.json')['lineages_without_held_key_label']
    return [p for p in PARENTS if p not in c]


def card(rep, goal, prereg):
    files = {}
    for p in PARENTS:
        x = rep['per_lineage'][str(p)]
        man, base = manifest(HERE / pathlib.Path(x['chain_dir']).parent), pathlib.Path(x['chain_dir']).name
        for j in range(t.LO, goal + 1):
            for rel in (f'labels/phase{j}.npz', f'skill/phase{j}.labels.npz', f'steps/phase{j}.steps.jsonl.gz'):
                files[f"{x['chain_dir']}/{rel}"] = man[f'{base}/{rel}']
    m174 = rj(HERE / 'evidence' / 'm174_second_round_20261218' / 'train' / 'DATASET_CARD.json')
    wide = t._CFG['base'] == 'safem251'
    return dict({k: m174[k] for k in ('schedule', 'executed_moves', 'decisions_per_phase') if k in m174}, name='M183 second long-cap round: training rollouts and labels', task='M183',
                created_by='lane A worker', indices=[t.LO, goal], complete=goal == t.HI, prereg=prereg, base=t._CFG['base'],
                parents='the committed index-251 models + Adam of the base, sha256 ' + json.dumps({str(p): h for p, h in t._CFG['sha'].items()}),
                source='GitHub-hosted runner jobs ' + ', '.join(sorted({j for x in rep['per_lineage'].values() for j in x['jobs']})),
                aux_fifo_start="indices 244..251 of the base's chain (digest-checked replay)", train_cap_frames={str(k): v for k, v in t.CAPS.items()},
                caps_note='a phase is 25,088 decisions from a fresh episode, so no episode is longer than that',
                inputs="the recipe's 612" + (" + x[612:630] = the final stack's shield first-hit frames" if wide else ' (x[552:570] = swept projectiles + static lasers)'),
                labels={'movement': "v3.1 (Stage 3) / v3-m3 (other stages), replaced by the shield's move on overridden decisions" + ('; the shield reads x[612:630]' if wide else ''),
                        'skill': "1 on M98's rule Bombs and the death-bomb rule's (confirmed by the game; held-key exceptions listed per lineage in train.json)"},
                extra_loss='1.0 x L_safe on 64 counting rows of the FIFO', seeds={str(p): [b, b + t.WIDTH183 - 1] for p, b in t.BLOCK183.items()},
                seeds_used={p: x['seeds'] for p, x in rep['per_lineage'].items()}, decisions=rep['decisions'],
                excluded='dev 42152-42167, the sealed range, CP1 173888-173983, pipelines 190600-190619, every lane-B block',
                limits=['labels come from a rule-based shield, not from outcomes', 'the schedule holds 6 Stage 6 phases of 36 per lineage'], files_sha256=files)


def report(name, write=True):
    d, goal = t.rebind183(), goal_of(name)
    if t._CFG['base'] == 'safem251':
        t.m175()
    per, stats = {}, {}
    for p in PARENTS:
        per[str(p)], stats[p] = lineage(d, p, goal)
    rep = {'task': 'M183', 'checkpoint': name.upper(), 'base': t._CFG['base'], 'indices': [t.LO, goal], 'per_lineage': per, 'audit': audit_ok(),
           'decisions': sum(x.get('decisions', 0) for x in per.values())}
    good = all(x['pass'] for x in per.values())
    if good and goal == t.HI and write:
        rep['avg'] = {str(p): avg.export(HERE / per[str(p)]['chain_dir'], HERE / per[str(p)]['chain_dir'] / f'cp1_model_phase{t.HI}.pt', OUT_DIR / 'train' / 'avg' / f'avg287_of_{p}.pt')
                      for p in PARENTS}
    rep['pass_all'] = bool(good and rep['audit']['pass'])
    rep['lineages_without_held_key_label'] = clean(per)
    if all(stats[p] for p in PARENTS):
        xs = [x for p in stats for x in stats[p].values()]
        rep['report_only'] = {'by_12_phases': by_blocks(stats, goal), 'by_stage': {f'S{s}': {q: r180.pool_side([x[q] for x in xs if x['stage'] == s]) for q in ('early', 'late')}
                                                                                 for s in sorted({x['stage'] for x in xs})},
                              'skip_norm': {str(p): stats[p][max(stats[p])]['skip_norm'] for p in PARENTS}}
    if write:
        out = OUT_DIR / 'train'
        t._wj(out / ('train.json' if name == 'cp0' else 's1.json'), rep)
        if good:
            t._wj(out / 'DATASET_CARD.json', card(rep, goal, t.m143.prereg_id()))
    print(json.dumps({k: v for k, v in rep.items() if k not in ('per_lineage', 'avg')}, indent=1, default=str))
    print(json.dumps({p: {k: x.get(k) for k in ('pass', 'jobs', 'rc', 'cpu', 'wall_s', 'conditions', 'failed_phases', 'decisions', 'strict_labels_ok')} for p, x in per.items()}, indent=1))
    return 0 if rep['pass_all'] else 1


def cmd_audit(a):
    t.rebind183()
    if t._CFG['base'] == 'safem251':
        t.m175()
    rc = t.m157.cmd_audit(a)
    if t._CFG['base'] == 'late251':
        return rc
    cmp_ = {}
    for p, j in t.AUDIT.items():
        f, c = pathlib.Path(a.work_dir) / f'audit_{p}_phase{j}.m175.json', t.chain_dir(p) / 'inputs175' / f'phase{j}.json'
        cmp_[str(p)] = bool(f.exists() and rj(f)['inputs_sha256'] == rj(c)['inputs_sha256'])
    t._wj(OUT_DIR / 'train' / 'audit' / 'inputs175_compare.json', cmp_)
    return rc if rc else (0 if all(cmp_.values()) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in ('s1', 'cp0'):
        sub.add_parser(n).add_argument('--no-write', action='store_true')
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=2)
    a = ap.parse_args(argv)
    return cmd_audit(a) if a.mode == 'audit' else report(a.mode, not a.no_write)


if __name__ == '__main__':
    sys.exit(main())
