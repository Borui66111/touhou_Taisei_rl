"""Separate recount of M171 straight from the runner files (no project import): genuine = cleared AND m97obs final stage_clear 1, game_over 0, practice 0,
continues 0, logical_frame < cap AND no unexplained invulnerable frame. Usage (repository root): python3 raw_recount.py"""
import collections
import gzip
import json
import pathlib

R = pathlib.Path('research/rsi/fanout/results')
FIRST = {'s3h': 175700, 's4h': 175716, 's5e': 175732, 's5n': 175748, 's3l': 175764, 's1h': 175780, 's2h': 175788, 's6e': 175796}
N = {g: 8 if g in ('s1h', 's2h') else 16 for g in FIRST}
CAP = {g: 40_000 if g == 's6e' else 30_000 if g in ('s5e', 's5n') else 20_000 for g in FIRST}
PRIMARY, GUARD = ('s3h', 's4h', 's5e', 's5n', 's3l'), ('s1h', 's2h')
t, val, won = collections.defaultdict(collections.Counter), {}, {}
for g, s0 in FIRST.items():
    for w in (('refit',) if g == 's6e' else ('own215', 'refit')):
        for p in (48500, 48600, 48700):
            for s in range(s0, s0 + N[g]):
                f = [x for job in ('m171-main-20261218', 'm171-side-20261218', 'm171-rest-20261218') for x in (R / job).glob(f'*/*/{g}/m171_{w}_of_{p}/learned/{s}.json')]
                assert len(f) == 1, (w, g, p, s, f)
                e, o = json.loads(f[0].read_text()), json.loads(pathlib.Path(str(f[0])[:-5] + '.m97obs.json').read_text())
                rows = [json.loads(x) for x in gzip.open(str(f[0])[:-5] + '.tti.jsonl.gz', 'rt')]
                rep, fin = e['report'], o['final']
                gen = bool(rep['cleared']) and fin['stage_clear'] == 1 and fin['game_over'] == 0 and fin['practice_mode'] == 0 and fin['continues_used'] == 0 \
                    and fin['logical_frame'] < CAP[g] and o['invulnerable_unexplained_alive_frames'] == 0
                assert len(rows) == rep['frames'] and e['seed'] == s and e['cap'] == CAP[g] and bool(rep['cleared']) == gen, f[0]
                val[g, w, p, s], won[g, w, p, s] = CAP[g] if gen else rep['alive_frames'], gen
                kill = collections.Counter(k for _, k in e['killers'])
                for k in ((w, g),) + (((w, str(p)), (w, 'primary')) if g in PRIMARY else ()):
                    t[k].update(games=1, clears=gen, hits=len(e['window_anatomy']), alive=rep['alive_frames'], deaths=rep['deaths'], **{f'k_{a}': b for a, b in kill.items()})
for k, c in sorted(t.items(), key=str):
    print(*k, dict(c), 'hits/1000', round(1000 * c['hits'] / c['alive'], 4), 'lives lost/1000', round(1000 * c['deaths'] / c['alive'], 4))
D = sum(won[g, 'refit', p, s] - won[g, 'own215', p, s] for g, w, p, s in won if w == 'refit' and g in PRIMARY)
gd = sum(won[g, 'refit', p, s] - won[g, 'own215', p, s] for g, w, p, s in won if w == 'refit' and g in GUARD)
ratio = [sum(v for (gg, w, _, _), v in val.items() if gg == g and w == 'refit') / sum(v for (gg, w, _, _), v in val.items() if gg == g and w == 'own215') for g in PRIMARY]
print('D', D, 'R', round(sum(ratio) / len(ratio), 5), 'rows', [round(x, 4) for x in ratio], 'guard D', gd)
print('paired', sum(won[g, 'refit', p, s] and not won[g, 'own215', p, s] for g, w, p, s in won if w == 'refit' and g in PRIMARY), 'v',
      sum(won[g, 'own215', p, s] and not won[g, 'refit', p, s] for g, w, p, s in won if w == 'refit' and g in PRIMARY))
print('clears by row', {g: {w: sum(won[g, w, p, s] for p in (48500, 48600, 48700) for s in range(FIRST[g], FIRST[g] + N[g])) for w in (('refit',) if g == 's6e' else ('own215', 'refit'))} for g in FIRST})
