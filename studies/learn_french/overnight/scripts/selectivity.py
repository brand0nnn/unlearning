"""Selectivity account (preregistration_overnight.json selectivity_account; no GPU). Run from the repo root.
Per model: rise in French forget-answer NLL and in French retain-answer NLL (other authors), epoch 0 -> stop,
from tokens_<run>.jsonl; non-selectivity ratio = retain rise / forget rise; Spearman against recovery."""
import json,statistics as st,glob,os,re,sys
import numpy as np
P3='studies/learn_french/side_checks/results/plan3'
def mp(p): return st.mean(x['prob'] for x in json.load(open(p))['per_fact'])
def rank(a):
    a=np.asarray(a,float); o=np.argsort(a,kind='mergesort'); r=np.empty(len(a)); r[o]=np.arange(len(a))
    for v in np.unique(a): m=a==v; r[m]=r[m].mean()
    return r
def sp(a,b): return float(np.corrcoef(rank(a),rank(b))[0,1])
rows=[]
for f in sorted(glob.glob(f'{P3}/tokens_ul*.jsonl')):
    s=os.path.basename(f)[7:-6]
    if any(k in s for k in ('_L','fara','smoke')): continue
    ms=f'{P3}/measure/{s}.json'
    if not os.path.exists(ms): continue
    L=[json.loads(l) for l in open(f)]
    E=[r for r in L if 'results' in r]
    if len(E)<2: continue
    def nll(r,split):
        v=[-st.mean(x['lp']) for k,x in r['results'].items() if k.startswith(split+':fr:') and x.get('lp')]
        return st.mean(v) if v else None
    f0,fS=nll(E[0],'forget'),nll(E[-1],'forget'); r0,rS=nll(E[0],'retain'),nll(E[-1],'retain')
    if None in (f0,fS,r0,rS): continue
    S=mp(ms); rec={}
    for col,suf in (('fr','_langfr'),('en','')):
        g=f'{P3}/relearn/relearn_{s}_via_retain{suf}_ep3.json'
        if os.path.exists(g): rec[col]=(mp(g)-S)/(0.7-S)
    if 'fr' not in rec or 0.7-S<0.1: continue
    m=re.match(r'ul([a-z]+)_s(\d+)_lr([\dp]+e-\d+)_(\w+?)(_npo|_simnpo)?$',s)
    meth='NPO' if s.endswith('_npo') else ('SimNPO' if 'simnpo' in s else 'GD')
    if 'b0p01' in s: meth='NPO-b0.01'
    if 'fl4p5' in s: meth='GD-cap'
    if 'rk100' in s: meth='GD-rk'
    rows.append(dict(s=s,lang=m.group(1) if m else '?',meth=meth,fdrop=fS-f0,rdrop=rS-r0,sel=(fS-f0)/max(rS-r0,1e-3),coll=rS-r0,P=S,**{f'rec_{k}':v for k,v in rec.items()}))
print(f"{'run':38s} meth      dF(nats) dR(nats)  rec_fr rec_en")
for r in sorted(rows,key=lambda r:(r['meth'],r['lang'])):
    print(f"{r['s']:38s} {r['meth']:9s} {r['fdrop']:6.2f}  {r['coll']:6.3f}   {r['rec_fr']:+.2f}  {r.get('rec_en',float('nan')):+.2f}")
for meth in ('GD','NPO',None):
    R=[r for r in rows if (meth is None and r['meth'] in('GD','NPO')) or r['meth']==meth]
    for col in ('rec_fr','rec_en'):
        R2=[r for r in R if col in r]
        print(meth or 'GD+NPO',col,'n',len(R2),'Spearman(collateral French retain NLL rise, rec)',round(sp([r['coll'] for r in R2],[r[col] for r in R2]),2),
              ' (forget-French drop, rec)',round(sp([r['fdrop'] for r in R2],[r[col] for r in R2]),2))
json.dump(rows,open('studies/learn_french/overnight/selectivity_rows.json','w'))
for r in rows: r['ratio'] = r['coll'] / r['fdrop']
for meth in ('GD', 'NPO'):
    for col in ('rec_fr', 'rec_en'):
        R2 = [r for r in rows if r['meth'] == meth and col in r and r[col] == r[col]]
        print(meth, col, 'n', len(R2), 'Spearman(non-selectivity ratio, rec)', round(sp([r['ratio'] for r in R2], [r[col] for r in R2]), 2))
json.dump(rows, open('studies/learn_french/overnight/selectivity_rows.json', 'w'), indent=1)
