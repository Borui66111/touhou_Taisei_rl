"""Separate recount of M173 straight from the runner files (no project import). Written and committed before any counted game was read.
Usage (repository root): python3 research/rsi/evidence/m173_stack_base_20261218/recount/raw_recount.py
Clears here are the reported clears (genuineness is checked by the driver); value = cap if cleared else alive frames."""
import collections
import gzip
import json
import pathlib

R = pathlib.Path('research/rsi/fanout/results')
DIRS = [R / 'm173-main-20261218', R / 'm173-rest-20261218']
PRE = {'ref': 'm173_ref_short143_of_', 'own': 'm173_own_own215_of_', 'safe': 'm173_safe_safe215_of_'}
SEEDS = {'s6h': range(182496, 182512), 's6l': range(182512, 182528), 's6n': range(182536, 182544), 's5l': range(182528, 182536), 's5h': range(182544, 182552)}
CAP = {'s6h': 40_000, 's6l': 40_000, 's6n': 40_000, 's5l': 30_000, 's5h': 30_000}
PRIMARY, GUARDS, P = ('s6h', 's6l'), ('s6n', 's5l', 's5h'), (48500, 48600, 48700)
val, won, t = {}, {}, collections.defaultdict(collections.Counter)
for g, seeds in SEEDS.items():
    for w, pre in PRE.items():
        for p in P:
            for s in seeds:
                f = [x for d in DIRS if d.exists() for x in d.glob(f'*/*/{g}/{pre}{p}/bomb/{s}.json')]
                assert len(f) == 1, (g, w, p, s, f)
                e, o = json.loads(f[0].read_text()), json.loads(open(str(f[0])[:-5] + '.m97obs.json').read())
                b = json.loads(open(str(f[0])[:-5] + '.bomb.json').read())
                k = json.loads(open(str(f[0])[:-5] + '.skip.json').read())
                rows = [json.loads(x) for x in gzip.open(str(f[0])[:-5] + '.shield.jsonl.gz', 'rt')]
                rep = e['report']
                win = bool(rep['cleared'])
                assert e['seed'] == s and e['cap'] == CAP[g] and len(rows) == rep['frames'] and k['skip'] == (w == 'safe') and k['model_sha256'] == e['model_sha256']
                val[g, w, p, s], won[g, w, p, s] = CAP[g] if win else rep['alive_frames'], win
                for key in ((g, w), (g, w, p), (w,)):
                    t[key].update(games=1, clears=win, hits=len(b['life_losses']), bombs=len(b['bombs']), deaths=rep['deaths'], decisions=len(rows),
                                  overrides=sum(r[2] for r in rows), alive_when_cut=int(not win and not o['final']['game_over']))
for key, c in sorted(t.items(), key=str):
    print(*key, dict(c), 'overrides/1000', round(1000 * c['overrides'] / c['decisions'], 1))


def comp(arm, ref, rows):
    d = sum(won[g, arm, p, s] - won[g, ref, p, s] for g in rows for p in P for s in SEEDS[g])
    r = [sum(val[g, arm, p, s] for p in P for s in SEEDS[g]) / sum(val[g, ref, p, s] for p in P for s in SEEDS[g]) for g in rows]
    pa = (sum(won[g, arm, p, s] and not won[g, ref, p, s] for g in rows for p in P for s in SEEDS[g]),
          sum(won[g, ref, p, s] and not won[g, arm, p, s] for g in rows for p in P for s in SEEDS[g]))
    return d, round(sum(r) / len(r), 5), [round(x, 4) for x in r], pa


for arm, ref in (('own', 'ref'), ('safe', 'ref'), ('safe', 'own')):
    print(arm, 'v', ref, 'primary D R rows paired', comp(arm, ref, PRIMARY), 'guards D', comp(arm, ref, GUARDS)[0])
