#!/usr/bin/env python3
"""M174 CP1 report addition (brief claude/taisei-rsi-worker-brief-20261218-e.md, lane A task 1): laser hits and body hits per 1,000 alive decisions
of M174's training rollouts, per 12 phases (216-227, 228-239, 240-251), pooled over the three lineages. REPORT ONLY: no rule of M174 reads it; lane B's
M175 uses the 240-251 numbers as its control.

Why a replay: the committed rollouts store a life loss per hit, not what hit the player. The killer is measured exactly as M157's `compare` replay and
M172's gate replay do it (m155_contact_check.killer on the two states around the hit: body > projectile (end / swept only) > laser > unknown).

THE REPLAY = M174's own audit replay child (m174_second_round.py `restore --audit` -> M157's digest-checked replay of a committed phase of this chain),
with two changes, both read-only for the game: (1) M157's independent recomputation of the swept inputs is off (as in M172; the committed inputs are the
check: the replay's inputs sha must equal the committed phase's), (2) the env class records the killer of every hit (alive 1 -> 0).
A phase counts only if: rc 0, 0 digest mismatches, 25,088 states, inputs sha = committed, and the number of recorded hits = the committed number of life
losses (bomb/phase<j>.json), which `m165.stats_of` counts as hits. Otherwise the phase is reported as failed and the block is not reported.
Rate: laser (resp. body, laser + body) hits / alive decisions x 1,000, alive decisions as `m165.stats_of` (the same denominator as the CP1 rule).
Modes: restore (child), run (local or runner; one process per phase), report (local, writes killers/killers.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PINS = {'m174_second_round.py': None, 'm155_contact_check.py': None}     # filled below from the files at import; recorded in every output
for _f in PINS:
    PINS[_f] = hashlib.sha256((HERE / _f).read_bytes()).hexdigest()

KILLERS = ('laser', 'body', 'projectile_end', 'projectile_swept_only', 'unknown')
BLOCKS = {'216-227': range(216, 228), '228-239': range(228, 240), '240-251': range(240, 252)}
PARENTS = (48500, 48600, 48700)
STATES = 25_088
OUT = HERE / 'evidence' / 'm174_second_round_20261218' / 'killers'
JOB = 'm174-killers-20261219'
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ pure (tested)
def phase_ok(rc, summary, swept_inputs_sha, committed_inputs_sha, hits, life_losses):
    return bool(rc == 0 and summary.get('digest_mismatches') == 0 and summary.get('states') == STATES and swept_inputs_sha == committed_inputs_sha
                and len(hits) == life_losses)


def block_rates(recs, alive):
    """Pure. recs: phase records {'ok', 'hits': [{'killer'}]} of one block (all lineages); alive: summed alive decisions of the same phases."""
    n = {k: sum(1 for r in recs for h in r['hits'] if h['killer'] == k) for k in KILLERS}
    per = {f'{k}_per_1000': 1000 * v / alive for k, v in n.items()}
    lb = n['laser'] + n['body']
    return {'phases': len(recs), 'ok': all(r['ok'] for r in recs), 'alive': alive, 'hits': sum(n.values()), 'by_killer': n, **per,
            'laser_body': lb, 'laser_body_per_1000': 1000 * lb / alive, 'hits_per_1000': 1000 * sum(n.values()) / alive}


# ------------------------------------------------------------------ child
def cmd_restore(argv):
    import m174_second_round as m174
    m157, m143 = m174.m157, m174.m143
    out = argv[argv.index('--out') + 1]
    orig_install = m157.install_swept
    m157.install_swept = lambda compare=0, independent=False: orig_install(compare=compare, independent=False)
    m114, hits = m143.wire114(), []
    real = m114.cmd_restore

    def restore(a):
        import m155_contact_check as cc
        from native_rl import torch_ppo

        class Killers(torch_ppo.TaiseiEnv):
            n = 0

            def step(self, action):
                before = self.prev
                r = super().step(action)
                if before[0].player.alive and not self.prev[0].player.alive:
                    hits.append({'step': Killers.n, 'killer': cc.killer(cc.projectile_contacts(before, self.prev)[0], cc.body_contacts(before, self.prev),
                                                                        cc.laser_contacts(before, self.prev))})
                Killers.n += 1
                return r
        torch_ppo.TaiseiEnv = Killers
        inner_exit = os._exit

        def _exit(code):
            if code == 0:
                pathlib.Path(f'{out}.killers.json').write_text(json.dumps({'hits': hits, 'steps': Killers.n}, sort_keys=True) + '\n')
            inner_exit(code)
        os._exit = _exit
        return real(a)
    m114.cmd_restore = restore
    return m174.cmd_restore(['restore'] + list(argv[1:]), audit=True)


# ------------------------------------------------------------------ local / runner
def cmd_run(a):
    import m174_second_round as m174
    m81 = __import__('m81_tti_shield')
    lo, hi = (int(x) for x in a.phases.split('-'))
    lineages = [int(x) for x in a.lineages.split(',')]
    work = pathlib.Path(a.work_dir)
    out = (pathlib.Path(a.out_dir) / 'killers') if a.out_dir else OUT
    work.mkdir(parents=True, exist_ok=True)
    jobs = [(p, j) for j in range(lo, hi + 1) for p in lineages if not (out / str(p) / f'phase{j}.json').exists()]
    if any(j < 216 or j > 251 for _, j in jobs) or any(p not in PARENTS for p, _ in jobs):
        sys.exit('M174 killers: phases 216..251 of the three lineages only')

    def one(p, j):
        o = work / f'k_{p}_phase{j}'
        rc, wall = m81._run(ME + ['restore', '--library', a.library, '--resource-path', a.resource_path, '--parent', str(p), '--phase', str(j), '--out', str(o)],
                            f'{o}.log')
        c = m174.chain_dir(p)
        rec = {'lineage': p, 'phase': j, 'rc': rc, 'wall_s': wall, 'pins': PINS, 'driver_sha256': _sha(__file__), 'library_sha256': _sha(a.library)}
        if rc == 0:
            s = json.loads(pathlib.Path(f'{o}.summary.json').read_text())
            x = json.loads(pathlib.Path(f'{o}.swept.json').read_text())
            k = json.loads(pathlib.Path(f'{o}.killers.json').read_text())
            t = json.loads((c / 'swept' / f'phase{j}.json').read_text())
            ll = len(json.loads((c / 'bomb' / f'phase{j}.json').read_text()).get('life_losses', []))
            rec.update(digest_mismatches=s['digest_mismatches'], states=s['states'], inputs_equal=x['inputs_sha256'] == t['inputs_sha256'], hits=k['hits'],
                       life_losses_committed=ll, ok=phase_ok(rc, s, x['inputs_sha256'], t['inputs_sha256'], k['hits'], ll))
            for suf in ('X.npy', 'K.npy', 'M.npy', 'S.npy', 'Y.npy'):
                pathlib.Path(f'{o}.{suf}').unlink(missing_ok=True)
        else:
            rec.update(ok=False, hits=[])
        (out / str(p)).mkdir(parents=True, exist_ok=True)
        (out / str(p) / f'phase{j}.json').write_text(json.dumps(rec, indent=1, sort_keys=True) + '\n')
        print(p, j, rc, wall, rec['ok'], len(rec['hits']), flush=True)
    errs = m81.pool_run([lambda p=p, j=j: one(p, j) for p, j in jobs], int(a.nproc))
    return 1 if errs else 0


def find(p, j):
    """The phase record: local evidence first, else the runner outputs of JOB (exactly one copy allowed)."""
    f = OUT / str(p) / f'phase{j}.json'
    if f.exists():
        return f
    fs = sorted((HERE / 'fanout' / 'results' / JOB).glob(f'*/killers/{p}/phase{j}.json'))
    if len(fs) > 1:
        sys.exit(f'two records of {p} / {j}')
    return fs[0] if fs else None


def cmd_report(a):
    import m174_second_round as m174
    m174.rebind174()
    m165 = m174.m165
    recs, rep = {}, {'task': 'M174', 'note': 'report only (brief 20261218-e); no M174 rule reads it', 'pins': PINS, 'driver_sha256': _sha(__file__),
                     'blocks': {}, 'by_lineage': {}}
    for b, js in BLOCKS.items():
        rs, alive = [], 0
        for p in PARENTS:
            for j in js:
                f = find(p, j)
                if f is None:
                    rs = None
                    break
                rs.append(json.loads(f.read_text()))
                alive += m165.stats_of(m174.chain_dir(p), j)['alive']
            if rs is None:
                break
        if rs is None:
            continue
        rep['blocks'][b] = block_rates(rs, alive)
        rep['by_lineage'][b] = {}
        for p in PARENTS:
            q = [r for r in rs if r['lineage'] == p]
            rep['by_lineage'][b][str(p)] = block_rates(q, sum(m165.stats_of(m174.chain_dir(p), j)['alive'] for j in js))
        recs[b] = rs
    rep['decisions'] = sum(r.get('states', 0) for rs in recs.values() for r in rs)
    rep['all_ok'] = bool(rep['blocks']) and all(v['ok'] for v in rep['blocks'].values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'killers.json').write_text(json.dumps(rep, indent=1, sort_keys=True) + '\n')
    print(json.dumps({b: {k: v for k, v in x.items() if k not in ()} for b, x in rep['blocks'].items()}, indent=1))
    return 0 if rep['all_ok'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'restore':
        return cmd_restore(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('run')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--out-dir', default=None)
    s.add_argument('--phases', default='216-251')
    s.add_argument('--lineages', default='48500,48600,48700')
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s = sub.add_parser('m174-killers')                               # runner entry (fan-out adds the reserved flags)
    for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--phases', required=True)
    s.add_argument('--lineages', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    s.add_argument('--label-procs', type=int, default=1)
    sub.add_parser('report')
    a = ap.parse_args(argv)
    return cmd_run(a) if a.mode in ('run', 'm174-killers') else cmd_report(a)


if __name__ == '__main__':
    sys.exit(main())
