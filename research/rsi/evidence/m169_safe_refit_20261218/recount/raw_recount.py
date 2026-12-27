"""Separate recount of M169's checkpoints straight from the runner files (no project import).
Usage (repository root): python3 raw_recount.py cp1 | cp2 | cp3"""
import collections
import gzip
import json
import pathlib
import sys

R = pathlib.Path('research/rsi/fanout/results')
cp = sys.argv[1]
ROWS = {'s3n': 175340, 's3h': 175360, 's4n': 175380, 's4h': 175400, 's5e': 175420}
if cp == 'cp1':
    ROWS = {g: ROWS[g] for g in ('s3h', 's4h', 's5e')}
if cp == 'cp3':
    ROWS = {g: 182416 + 16 * i for i, g in enumerate(ROWS)}
ref, arm = ('ce', 'safe_skip') if cp == 'cp1' else ('own215', 'safe215')
src = {w: [(f'm169-{cp}-20261218', cp, f'm169_{w}_of_')] for w in (ref, arm)}
if cp == 'cp2':
    src[ref] = [('m165-cp2-20261217', 'cp2', 'm165_own215_of_')]
t = collections.defaultdict(lambda: collections.Counter())
val, won = {}, {}
for w, places in src.items():
    for job, sub, pre in places:
        for g, s0 in ROWS.items():
            for p in (48500, 48600, 48700):
                for s in range(s0, s0 + 16):
                    f = list((R / job).glob(f'*/{sub}/{g}/{pre}{p}/learned/{s}.json'))
                    assert len(f) == 1, (w, g, p, s, f)
                    e = json.loads(f[0].read_text())
                    rows = [json.loads(x) for x in gzip.open(str(f[0])[:-5] + '.tti.jsonl.gz', 'rt')]
                    cap = 30_000 if g == 's5e' else 20_000
                    rep = e['report']
                    win = bool(rep['cleared'])
                    assert len(rows) == rep['frames'] and e['seed'] == s and (not win or e['genuine'])
                    val[g, w, p, s], won[g, w, p, s] = cap if win else rep['alive_frames'], win
                    for k in ((w,), (w, g), (w, p)):
                        t[k].update(games=1, clears=win, hits=len(e['window_anatomy']), alive=rep['alive_frames'], deaths=rep['deaths'], override=sum(r[3] == 2 for r in rows))
for k, c in sorted(t.items(), key=str):
    print(*k, dict(c), 'hits/1000 alive', round(1000 * c['hits'] / c['alive'], 4), 'overridden/alive %', round(100 * c['override'] / c['alive'], 2))
D = sum(won[g, arm, p, s] - won[g, ref, p, s] for g, w, p, s in won if w == arm)
ratio = [sum(v for (gg, w, _, _), v in val.items() if gg == g and w == arm) / sum(v for (gg, w, _, _), v in val.items() if gg == g and w == ref) for g in ROWS]
print('D', D, 'R', round(sum(ratio) / len(ratio), 5), 'rows', [round(x, 4) for x in ratio])
print('paired', sum(won[g, arm, p, s] and not won[g, ref, p, s] for g, w, p, s in won if w == arm), 'v', sum(won[g, ref, p, s] and not won[g, arm, p, s] for g, w, p, s in won if w == arm))
a, b = t[(arm,)], t[(ref,)]
print('Q', round(a['hits'] * b['alive'] / (a['alive'] * b['hits']), 5))
