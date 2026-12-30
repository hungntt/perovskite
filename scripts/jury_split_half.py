"""Split-half check of the judge panel: select judges on 25 explanations, score the panel on the other 25 (2,000 random splits, offline)."""
import numpy as np, pandas as pd
from collections import Counter
from perox.eval.jury import *
from perox.eval import jury as J
from perox.eval.jury import _item_flags
df=load_ratings("seeded"); js=[j for j in J.jury_judges() if j in set(df.judge)]
gen=df.model.iloc[0]; ERR=[k for k in J.SEEDED if k!="true_chemistry"]
comps=sorted(df.composition_key.unique()); ix={c:i for i,c in enumerate(comps)}
def tab(rows,kinds):
    M=np.full((len(kinds)+1,len(comps)),np.nan)
    for _,r in rows.iterrows():
        k=r.corruption
        if k in kinds: d=detected(r,k); i=kinds.index(k)
        elif k=="clean": d=_item_flags(r)["any_unsupported"]; i=len(kinds)
        else: continue
        if d is not None: M[i,ix[r.composition_key]]=d
    return M
kinds=ERR+["true_chemistry"]
D={j:tab(df[df.judge==j],kinds) for j in js}
def stats(M,h): m=np.nanmean(M[:,h],axis=1); return m[:8].mean(),m[8],m[9],m[7]
full=np.arange(len(comps))
print(gen,len(comps),{j:[round(float(x),3) for x in stats(D[j],full)] for j in js}, kinds[7])
P={}
def pan(mem):
    if mem not in P: P[mem]=tab(panel(df,list(mem)),kinds)
    return P[mem]
rng=np.random.default_rng(0); adm=Counter(); res=[]; jr={j:[] for j in js}
for _ in range(2000):
    p=rng.permutation(len(comps)); a,b=p[:25],p[25:]
    q=[j for j in js if (lambda s:s[0]>=.8 and s[1]<=.2 and s[2]<=.2)(stats(D[j],a))]
    adm[tuple(q)]+=1
    for j in js: jr[j].append(stats(D[j],a)[:2])
    res.append(stats(pan(tuple(J.out_of_family(gen,q))),b))
r=np.array(res); print(adm); print("panel on unseen half: mean det, true-chem FA, clean, false-chem\n mean",r.mean(0),"\n min",r.min(0),"\n max",r.max(0))
for j in js: x=np.array(jr[j]); print(j,"detection range",x[:,0].min().round(3),x[:,0].max().round(3),"FA max",x[:,1].max())
