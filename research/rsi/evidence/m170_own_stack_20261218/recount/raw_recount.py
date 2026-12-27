"""Separate recount of M170 straight from the runner files (no project import). Usage (repository root): python3 raw_recount.py"""
import collections
import gzip
import json
import pathlib

R, CAP = pathlib.Path('research/rsi/fanout/results'), 40_000
NEW, OLD = [R / 'm170-main-20261218', R / 'm170-rest-20261218'], [R / 'm166-main-20261217', R / 'm166-rest-20261217']
SRC = {('s6h', 'own'): (NEW, 'm170_own_own215_of_'), ('s6h', 'ref'): (OLD, 'm166_laser_short143_of_'), ('s6l', 'own'): (NEW, 'm170_own_own215_of_'), ('s6l', 'ref'): (NEW, 'm170_ref_short143_of_')}
SEEDS = {'s6h': range(182100, 182124), 's6l': range(182400, 182416)}
val, won, t = {}, {}, collections.defaultdict(collections.Counter)
for (g, w), (dirs, pre) in SRC.items():
    for p in (48500, 48600, 48700):
        for s in SEEDS[g]:
            f = [x for d in dirs if d.exists() for x in d.glob(f'*/*/{g}/{pre}{p}/bomb/{s}.json')]
            assert len(f) == 1, (g, w, p, s, f)
            e, o = json.loads(f[0].read_text()), json.loads(open(str(f[0])[:-5] + '.m97obs.json').read())
            b = json.loads(open(str(f[0])[:-5] + '.bomb.json').read())
            rows = [json.loads(x) for x in gzip.open(str(f[0])[:-5] + '.shield.jsonl.gz', 'rt')]
            rep = e['report']
            win = bool(rep['cleared'])
            assert e['seed'] == s and e['cap'] == CAP and len(rows) == rep['frames']
            val[g, w, p, s], won[g, w, p, s] = CAP if win else rep['alive_frames'], win
            for k in ((g, w), (g, w, p)):
                t[k].update(games=1, clears=win, hits=len(b['life_losses']), bombs=len(b['bombs']), deaths=rep['deaths'], decisions=len(rows), overrides=sum(r[2] for r in rows), fallbacks=sum(r[5] for r in rows),
                            alive_when_cut=int(not win and not o['final']['game_over']))
for k, c in sorted(t.items(), key=str):
    print(*k, dict(c), 'overrides/1000', round(1000 * c['overrides'] / c['decisions'], 1))
D = {g: sum(won[g, 'own', p, s] - won[g, 'ref', p, s] for p in (48500, 48600, 48700) for s in SEEDS[g]) for g in SEEDS}
r = {g: sum(v for (gg, w, _, _), v in val.items() if (gg, w) == (g, 'own')) / sum(v for (gg, w, _, _), v in val.items() if (gg, w) == (g, 'ref')) for g in SEEDS}
print('D', D, sum(D.values()), 'R', round(sum(r.values()) / 2, 5), r)
for g in SEEDS:
    print(g, 'paired', sum(won[g, 'own', p, s] and not won[g, 'ref', p, s] for p in (48500, 48600, 48700) for s in SEEDS[g]), 'v',
          sum(won[g, 'ref', p, s] and not won[g, 'own', p, s] for p in (48500, 48600, 48700) for s in SEEDS[g]))
