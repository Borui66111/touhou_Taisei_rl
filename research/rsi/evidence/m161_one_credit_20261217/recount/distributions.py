import json,glob,collections,statistics as st,sys
d=sys.argv[1]; TH={'e':50,'n':125}[d]; B='/home/claude/rsi_work/research/rsi/fanout/results/m161-cp1-20261217/*/cp1/'
G=[json.load(open(f)) for f in glob.glob(B+'games/*.json')]; G=[g for g in G if g.get('diff')==d]; assert len(G)==48
T=[g['stages'][-1]['end']['deaths'] for g in G]; print(d,'distinct final digests',len({g['stages'][-1]['end']['digest'] for g in G}),'| lives lost hist',sorted(collections.Counter(T).items()),'mean',round(st.mean(T),2),'var',round(st.pvariance(T),2))
for k in range(6): print('  stage',k+1,sorted(collections.Counter(g['stages'][k]['end']['deaths']-g['stages'][k]['start']['deaths'] for g in G).items()),end='')
print(); print('reserve at the end',sorted(collections.Counter(g['stages'][-1]['end']['lives'] for g in G).items()),'lowest reserve at any stage start',min(s['start']['lives'] for g in G for s in g['stages']))
tot=collections.Counter(); sp={}; ks=collections.Counter()
for g in G:
    for s in g['stages']:
        pre=glob.glob(f"{B}{s['row']}/*_of_{g['lineage']}/bomb/{s['seed']}.bomb.json")[0][:-10]; b=json.load(open(pre+'.bomb.json')); c=dict(json.load(open(pre+'.contact.json'))['killers']); o=json.load(open(pre+'.m97obs.json'))
        sv=[x['step'] for x in b['bombs'] if not x['alive'][0] and x['bombs_used_delta']>0 and x['alive'][1]]
        un=[h for h in b['life_losses'] if not any(h['step']<u<=h['step']+15 for u in sv)]; dl=s['end']['deaths']-s['start']['deaths']
        free=len(un)-dl; tot['unsaved']+=len(un); tot['deaths']+=dl; tot['free']+=free
        if free:
            q=[h for h in un if b['steps']-h['step']==259] if s['stage']==3 else []
            sp[g['lineage'],g['first_seed'],s['stage']]=(free,len(q),s['end']['voltage'],g['stages'][-1]['end']['lives'])
            un=[h for h in un if h not in q]
        for h in un: ks[s['stage'],'stock 0' if h['stock_before']==0 else 'stock > 0']+=1
print(dict(tot)); print('hits that cost no life by stage',collections.Counter(k[2] for k in sp),'all at the bonus-spell moment',all(v[0]==v[1] for v in sp.values()),'their voltage min',min((v[2] for v in sp.values()),default=None))
v3=[g for g in G if g['stages'][2]['end']['voltage']>=TH]; print('games with S3 voltage >=',TH,len(v3),'set equal',{(g['lineage'],g['first_seed']) for g in v3}=={k[:2] for k in sp}); print('reserve at the end of those games',sorted(v[3] for v in sp.values())); print('real losses by stock',dict(ks))
