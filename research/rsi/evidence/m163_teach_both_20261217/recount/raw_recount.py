"""M163 independent recount from raw runner files (no project module imported). Usage: m163raw.py cp1|cp2"""
import json,glob,sys,collections
R='/home/claude/rsi_work/research/rsi/fanout/results/'
DES={'cp1':{'s2h':(187120,20000),'s3n':(187320,20000),'s3h':(187420,20000)},
     'cp2':{'s3n':(175340,20000),'s3h':(175360,20000),'s4n':(175380,20000),'s4h':(175400,20000),'s5e':(175420,30000)},
     'self':{'s1h':(187020,20000),'s2h':(187120,20000),'s3e':(187220,20000),'s3n':(187320,20000),'s3h':(187420,20000)}}
cp=sys.argv[1]; D=DES[cp]
def pat(w,g,p,s):
    if cp=='self': return f'm153-cp2-*/*/cp2/{g}/m153_{ {"REF":"scale179","ARM":"dbt179"}[w]}_of_{p}/learned/{s}.json'
    if w=='REF' and cp=='cp1': return f'm153-cp2-*/*/cp2/{g}/m153_dbt179_of_{p}/learned/{s}.json'
    return f'm163-{cp}-20261217/*/{cp}/{g}/*{"dbt179" if w=="REF" else "dbs215"}_of_{p}/learned/{s}.json'
def one(w,g,p,s):
    f=glob.glob(R+pat(w,g,p,s)); assert len(f)==1,(w,g,p,s,f); f=f[0]; e=json.load(open(f)); o=json.load(open(f[:-5]+'.m97obs.json')); n=o['final']; h=json.load(open(f[:-5]+'.win.json'))
    cap=D[g][1]; assert e['cap']==cap and e['seed']==s
    cl=bool(e['report']['cleared']); ge=cl and n['stage_clear']==1 and n['game_over']==0 and n['practice_mode']==0 and n['continues_used']==0 and n['logical_frame']<cap and o['invulnerable_unexplained_alive_frames']==0
    wa=e['window_anatomy']; al=[x for x in wa if x['allowed']]
    return dict(cl=cl,ge=ge,v=cap if cl else e['report']['alive_frames'],hits=len(h['hits']),al=len(al),sv=sum(x['saved'] for x in al),d=n['deaths'],alive=e['report']['alive_frames'],cut=not cl and not n['game_over'],bombs=n['bombs_used'])
tot=collections.Counter(); rat=[]; byl=collections.Counter(); pa=pr=0
for g,(s0,cap) in D.items():
    q=[(p,one('REF',g,p,s),one('ARM',g,p,s)) for p in (48500,48600,48700) for s in range(s0,s0+16)]
    S=lambda i,k:sum(x[i][k] for x in q); r=S(2,'v')/S(1,'v'); rat.append(r); a=sum(x[2]['ge'] and not x[1]['ge'] for x in q); b=sum(x[1]['ge'] and not x[2]['ge'] for x in q); pa+=a; pr+=b
    for i,w in ((1,'REF'),(2,'ARM')):
        for k in ('ge','hits','al','sv','d','alive','cut','bombs'): tot[w,k]+=S(i,k)
        tot[w,'nongen']+=sum(x[i]['cl'] and not x[i]['ge'] for x in q)
        for p in (48500,48600,48700): byl[w,p]+=sum(x[i]['ge'] for x in q if x[0]==p)
    print(g,'REF',S(1,'ge'),'ARM',S(2,'ge'),'ratio',round(r,4),'only ARM/REF',a,b,'hits',S(1,'hits'),S(2,'hits'),'lives lost',S(1,'d'),S(2,'d'),'cut',S(1,'cut'),S(2,'cut'))
print('TOTAL REF',tot['REF','ge'],'ARM',tot['ARM','ge'],'D',tot['ARM','ge']-tot['REF','ge'],'R',round(sum(rat)/len(rat),4),'paired',pa,pr,'not genuine',tot['REF','nongen'],tot['ARM','nongen'])
for w in ('REF','ARM'): print(w,'recall',round(tot[w,'sv']/max(1,tot[w,'al']),4),tot[w,'sv'],'/',tot[w,'al'],'hits',tot[w,'hits'],'per 1000 alive',round(1000*tot[w,'hits']/tot[w,'alive'],3),'lives lost',tot[w,'d'],'bombs',tot[w,'bombs'],'by lineage',[byl[w,p] for p in (48500,48600,48700)])
