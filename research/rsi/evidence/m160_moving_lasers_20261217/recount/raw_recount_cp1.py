"""M160 CP1 independent recount from the raw runner directories (no project module imported)."""
import json,glob,os,collections
from fractions import Fraction as F
R='/home/claude/rsi_work/research/rsi/fanout/results/'
SE={'s5n':range(185100,185116),'s6e':range(185200,185216),'s3l':range(180200,180208),'s4l':range(175200,175208)}
CAP={'s5n':30000,'s6e':30000,'s3l':20000,'s4l':20000}
def one(pat,g,p,s):
    f=glob.glob(f'{R}{pat}/*/cp1/{g}/*_of_{p}/bomb/{s}.json'); f=[x for x in f if ('ltc' in x) or ('m155_body' in x)]
    assert len(f)==1,(g,p,s,f); f=f[0]
    e=json.load(open(f)); o=json.load(open(f[:-5]+'.m97obs.json')); b=json.load(open(f[:-5]+'.bomb.json')); c=json.load(open(f[:-5]+'.contact.json'))
    n=o['final']; assert e['seed']==s and e['cap']==CAP[g]
    cl=bool(e['report'].get('cleared',e['report'].get('stage_clear')))
    gen=cl and n['stage_clear']==1 and n['game_over']==0 and n['practice_mode']==0 and n['continues_used']==0 and n['logical_frame']<CAP[g] and o['invulnerable_unexplained_alive_frames']==0
    al=e['report']['alive_frames']; end='clear' if gen else 'lost' if n['game_over'] else 'cut' if n['logical_frame']>=CAP[g] else '?'
    return dict(clear=cl,gen=gen,val=CAP[g] if cl else al,end=end,deaths=n['deaths'],hits=len(c['killers']),k=collections.Counter(x[1] for x in c['killers']),bombs=n['bombs_used'],frame=n['logical_frame'])
D={}
for g in SE:
    for p in (48500,48600,48700):
        for s in SE[g]:
            D[g,p,s]=(one('m155-cp1-*',g,p,s),one('m160-cp1-20261217',g,p,s))
out={}
for g in SE:
    rows=[v for (q,_,_),v in D.items() if q==g]; a={}
    for i,w in ((0,'REF'),(1,'ARM')):
        x=[r[i] for r in rows]; k=collections.Counter()
        for e in x:k.update(e['k'])
        a[w]=dict(n=len(x),clears=sum(e['gen'] for e in x),nongen=sum(e['clear'] and not e['gen'] for e in x),ends=dict(collections.Counter(e['end'] for e in x)),lives_lost=sum(e['deaths'] for e in x),hits=sum(e['hits'] for e in x),killers=dict(k),bombs=sum(e['bombs'] for e in x),val=sum(e['val'] for e in x),
          clear_frames_mean=round(sum(e['frame'] for e in x if e['gen'])/max(1,sum(e['gen'] for e in x))))
    a['ratio']=float(F(a['ARM']['val'],a['REF']['val'])); a['only']=(sum(r[1]['gen'] and not r[0]['gen'] for r in rows),sum(r[0]['gen'] and not r[1]['gen'] for r in rows))
    out[g]=a; print(g,json.dumps(a))
pr=['s5n','s6e']; print('D',sum(out[g]['ARM']['clears']-out[g]['REF']['clears'] for g in pr),'R',round(sum(out[g]['ratio'] for g in pr)/2,4),'guard D',sum(out[g]['ARM']['clears']-out[g]['REF']['clears'] for g in ('s3l','s4l')))
