"""M167: M161's independent recount on M167's raw runner files (no project module imported). Usage, from the repository root: raw_recount.py h|l|pipe"""
import json,glob,sys,collections
d=sys.argv[1]; R='research/rsi/fanout/results/m167-cp1-20261218/*/cp1/'
FI={'h':range(175500,175596,6),'l':range(175600,175696,6),'pipe':[175440]}[d]; DI={'h':3,'l':4,'pipe':3}[d]
if d=='pipe': R='research/rsi/evidence/m167_hard_one_credit_20261218/checks/pipeline/laser/'
CAPS={1:20000,2:20000,3:20000,4:20000,5:30000,6:40000}
G=[]
for f0 in FI:
    for p in ((48600,) if d=='pipe' else (48500,48600,48700)):
        f=glob.glob(f'{R}games/{p}_{f0}.json'); assert len(f)==1,(p,f0,f); g=json.load(open(f[0])); S=g['stages']; bad=[]
        base=f[0].split('games/')[0]
        for i,s in enumerate(S):
            a,e=s['start'],s['end']; o=json.load(open(glob.glob(f"{base}{s['row']}/*_of_{p}/bomb/{s['seed']}.m97obs.json")[0]))
            if (s['stage'],s['seed'],a['stage_id'],a['difficulty'],s['cap'])!=(i+1,f0+i,i+1,DI,CAPS[i+1]): bad.append(('order',i+1))
            if a['continues_used'] or e['continues_used'] or a['practice_mode'] or e['practice_mode']: bad.append(('continue/practice',i+1))
            if o['invulnerable_unexplained_alive_frames']: bad.append(('invulnerable',i+1))
            if s['account']['unexplained'] if 'account' in s else False: bad.append(('gain',i+1))
            if i and (not S[i-1]['cleared'] or a['deaths']!=S[i-1]['end']['deaths'] or a['bombs_used']!=S[i-1]['end']['bombs_used']): bad.append(('carry',i+1))
            if s['cleared'] and (e['game_over'] or e['logical_frame']>=s['cap']+1 or e['episode_status']!=S[0]['end']['episode_status'] and S[0]['cleared']): bad.append(('clear status',i+1))
        n=sum(s['cleared'] for s in S); win=n==6 and len(S)==6 and not S[-1]['end']['game_over']
        assert win==g['one_credit_clear'],(p,f0)
        L=S[-1]; G.append(dict(p=p,f=f0,n=n,win=win,bad=bad,end='clear' if win else 'lost' if L['end']['game_over'] else 'cap',at=L['stage'],S=S,dec=g['decisions'],deaths=L['end']['deaths']))
print('games',len(G),'one-credit clears',sum(g['win'] for g in G),'by lineage',{p:sum(g['win'] for g in G if g['p']==p) for p in (48500,48600,48700)},'with problems',[(g['p'],g['f'],g['bad']) for g in G if g['bad']])
print('cleared games',[(g['p'],g['f'],'lives lost',g['deaths'],'reserve',g['S'][-1]['end']['lives']) for g in G if g['win']])
print('stages cleared mean',round(sum(g['n'] for g in G)/len(G),3),'hist',sorted(collections.Counter(g['n'] for g in G).items()),'ended',collections.Counter((g['end'],g['at']) for g in G),'decisions',sum(g['dec'] for g in G))
for k in range(1,7):
    X=[g['S'][k-1] for g in G if len(g['S'])>=k]
    if X: m=lambda q:round(sum(x['start'][q] for x in X)/len(X),2); print('stage',k,'entered',len(X),'cleared',sum(x['cleared'] for x in X),'lives lost',sum(x['end']['deaths']-x['start']['deaths'] for x in X),'start lives',m('lives'),'bombs',m('bombs'),'power',m('stored_power'))
