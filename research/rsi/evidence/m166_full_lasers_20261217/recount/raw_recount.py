"""M166 independent recount straight from the runner files (no project module imported). Run from the repository root."""
import json, glob, collections
R = 'research/rsi/fanout/results/'
ROWS = {'s6n': (182000, 24, 40000), 's6h': (182100, 24, 40000), 's5l': (182200, 24, 30000), 's6e': (182300, 8, 40000), 's6l': (182400, 16, 40000)}
L = (48500, 48600, 48700)


def one(w, g, p, s):
    f = glob.glob(f'{R}m166-*-20261217/*/*/{g}/m166_{w}_short143_of_{p}/bomb/{s}.json')
    assert len(f) == 1, (w, g, p, s, f)
    e, o = json.load(open(f[0])), json.load(open(f[0][:-5] + '.m97obs.json'))
    n, cap = o['final'], ROWS[g][2]
    rep = e.get('report', e)
    cl = bool(rep['cleared'])
    ok = n['stage_clear'] == 1 and n['game_over'] == 0 and n['practice_mode'] == 0 and n['continues_used'] == 0 and n['logical_frame'] < cap \
        and o['invulnerable_unexplained_alive_frames'] == 0
    return dict(cl=cl, ge=cl and ok, v=cap if cl else rep['alive_frames'], d=n['deaths'], b=n['bombs_used'], cut=not cl and not n['game_over'], rest='m166-rest' in f[0])


t, ratios, pa, pr, by = collections.Counter(), [], 0, 0, collections.Counter()
for g, (s0, k, cap) in ROWS.items():
    if g == 's6l':
        q = [(p, one('full', g, p, s)) for p in L for s in range(s0, s0 + k)]
        print(g, 'FULL alone', sum(x['ge'] for _, x in q), 'of', len(q), 'by lineage', [sum(x['ge'] for z, x in q if z == p) for p in L], 'not genuine', sum(x['cl'] and not x['ge'] for _, x in q),
              'cut', sum(x['cut'] for _, x in q), 'from rest', sum(x['rest'] for _, x in q))
        continue
    q = [(p, one('full', g, p, s), one('laser', g, p, s)) for p in L for s in range(s0, s0 + k)]
    S = lambda i, key: sum(x[i][key] for x in q)
    r, a, b = S(2, 'v') / S(1, 'v'), sum(x[2]['ge'] and not x[1]['ge'] for x in q), sum(x[1]['ge'] and not x[2]['ge'] for x in q)
    print(g, 'FULL', S(1, 'ge'), 'LASER', S(2, 'ge'), 'of', len(q), 'ratio', round(r, 4), 'only LASER / FULL', a, b, 'lives lost', S(1, 'd'), S(2, 'd'), 'Bombs', S(1, 'b'), S(2, 'b'), 'cut', S(1, 'cut'), S(2, 'cut'),
          'not genuine', sum(x[i]['cl'] and not x[i]['ge'] for x in q for i in (1, 2)), 'by lineage', [[sum(x[i]['ge'] for x in q if x[0] == p) for p in L] for i in (1, 2)], 'from rest', S(1, 'rest') + S(2, 'rest'))
    if g != 's6e':
        ratios.append(r)
        pa, pr = pa + a, pr + b
        for i, w in ((1, 'F'), (2, 'L')):
            t[w] += S(i, 'ge')
            t[w + 'd'] += S(i, 'd')
print('PRIMARY FULL', t['F'], 'LASER', t['L'], 'D', t['L'] - t['F'], 'R', round(sum(ratios) / 3, 4), 'paired', pa, pr, 'lives lost', t['Fd'], t['Ld'])
