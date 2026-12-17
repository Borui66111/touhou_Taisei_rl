import json,glob,collections,statistics as st
R='/home/claude/rsi_work/research/rsi/fanout/results/m161-cp1-20261217/*/cp1/'
G=[json.load(open(f)) for f in sorted(glob.glob(R+'games/*.json')) if f.split('/')[-1].count('.')==1]
G=[g for g in G if g['diff']=='e']; print(len(G),'games; distinct final digests',len({g['stages'][-1]['end']['digest'] for g in G}),'distinct decision counts',len({g['decisions'] for g in G}),'libs',len({g['library_sha256'] for g in G}))
L=[[s['end']['deaths']-s['start']['deaths'] for s in g['stages']] for g in G]
for k in range(6): print('stage',k+1,'losses hist',sorted(collections.Counter(l[k] for l in L).items()),'var/mean',round(st.pvariance([l[k] for l in L])/max(1e-9,st.mean([l[k] for l in L])),2))
T=[sum(l) for l in L]; print('total hist',sorted(collections.Counter(T).items()),'mean',round(st.mean(T),2),'var',round(st.pvariance(T),2))
print('min reserve at any stage start',min(s['start']['lives'] for g in G for s in g['stages']),'min reserve at end',min(g['stages'][-1]['end']['lives'] for g in G))
g=G[0]; print(json.dumps(g['stages'][5])[:1800])
# independent account: lives_end = 2 + gains - deaths; where gains come from
for g in G[:0]: pass
w=collections.Counter()
for g in G:
    for s in g['stages']:
        for k,v in (s.get('account') or {}).items():
            if isinstance(v,(int,)): w[k]+=v
print(dict(w)); print({k:(str(v)[:300]) for k,v in G[0]['stages'][4]['account'].items()})
gain=collections.Counter(g['stages'][-1]['end']['lives']+g['stages'][-1]['end']['deaths']-2 for g in G); print('lives gained per game',sorted(gain.items()))
