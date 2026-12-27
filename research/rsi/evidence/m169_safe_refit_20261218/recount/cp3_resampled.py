"""Report only (written after CP3's verdict; no rule): seed-resampled 95 % intervals of CP3's D and R, and D / R per lineage, straight from the runner
files (no project import). A seed is one cluster (its three lineages); seeds are resampled within each row, 10,000 draws, random seed 169.
Usage (repository root): python3 research/rsi/evidence/m169_safe_refit_20261218/recount/cp3_resampled.py"""
import json
import pathlib
import random

R = pathlib.Path('research/rsi/fanout/results/m169-cp3-20261218')
ROWS = {g: 182416 + 16 * i for i, g in enumerate(('s3n', 's3h', 's4n', 's4h', 's5e'))}
P = (48500, 48600, 48700)
val, won = {}, {}
for w in ('own215', 'safe215'):
    for g, s0 in ROWS.items():
        cap = 30_000 if g == 's5e' else 20_000
        for p in P:
            for s in range(s0, s0 + 16):
                f = list(R.glob(f'*/cp3/{g}/m169_{w}_of_{p}/learned/{s}.json'))
                assert len(f) == 1, (w, g, p, s)
                rep = json.loads(f[0].read_text())['report']
                won[g, w, p, s] = bool(rep['cleared'])
                val[g, w, p, s] = cap if rep['cleared'] else rep['alive_frames']


def dr(seeds, lineages=P):
    d, ratios = 0, []
    for g, ss in seeds.items():
        a = sum(val[g, 'safe215', p, s] for s in ss for p in lineages)
        b = sum(val[g, 'own215', p, s] for s in ss for p in lineages)
        d += sum(won[g, 'safe215', p, s] - won[g, 'own215', p, s] for s in ss for p in lineages)
        ratios.append(a / b)
    return d, sum(ratios) / len(ratios)


full = {g: list(range(s0, s0 + 16)) for g, s0 in ROWS.items()}
rng, ds, rs = random.Random(169), [], []
for _ in range(10_000):
    d, r = dr({g: rng.choices(ss, k=len(ss)) for g, ss in full.items()})
    ds.append(d)
    rs.append(r)
ds.sort()
rs.sort()
out = {'D': dr(full)[0], 'R': round(dr(full)[1], 5), 'D_95': [ds[250], ds[9749]], 'R_95': [round(rs[250], 4), round(rs[9749], 4)],
       'per_lineage': {str(p): dict(zip(('D', 'R'), (lambda x: (x[0], round(x[1], 4)))(dr(full, (p,))))) for p in P}}
print(json.dumps(out, indent=1))
