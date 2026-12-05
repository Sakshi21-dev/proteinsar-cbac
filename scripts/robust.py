#!/usr/bin/env python3
"""Resampling for the spectral arm. Usage: python3 robust.py SRC OUT"""
import numpy as np, pandas as pd, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import sys, os
SRC, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
P = lambda f: os.path.join(SRC, f)
def find(*c):
    for x in c:
        if os.path.exists(x): return x
    sys.exit("not found: " + " | ".join(c))
chem=pd.read_csv(P("pocket_chemistry.csv")); d3=pd.read_csv(P("enriched_pocket_descriptors_3tool.csv"))
spec=pd.read_csv(find(P("spectral_features.csv"), os.path.join(OUT,"spectral_features.csv")))
cl=pd.read_csv(find(os.path.join(SRC,"t2dm_results","audit_v1","clusters_30.csv"),
                    os.path.join(OUT,"clusters_30.csv"), P("clusters_30.csv")))
val=pd.read_csv(find(os.path.join(OUT,"ligand_validation_per_entry.csv"),
                     P("ligand_validation_per_entry.csv")))
m=d3.merge(chem,on=["protein","pocket_id"]).sort_values(["druggability","volume","pocket_id"],ascending=[False,False,True])
b=m.groupby("protein",as_index=False).first(); b["y"]=((b.hydrophobic-b.charged)>0).astype(int)
df=b.merge(spec,on="protein").merge(cl,on="protein").merge(val[["pdb","dca"]],left_on="protein",right_on="pdb",how="left")
df=df[pd.to_numeric(df.dca,errors="coerce")<=4].reset_index(drop=True)
FEAT=[c for c in spec.columns if c!="protein"]
X=df[FEAT].values; y=df.y.values; g=df.cluster.values
print(f"validated subset: n={len(y)} clusters={len(set(g))}")

def grouped_auc(yy, reps=5):
    P=np.zeros((len(yy),reps))
    for i,s in enumerate(range(42,42+reps)):
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,yy,groups=g):
            P[te,i]=RandomForestClassifier(200,max_depth=6,random_state=42,n_jobs=-1).fit(X[tr],yy[tr]).predict_proba(X[te])[:,1]
    return roc_auc_score(yy,P.mean(1)), P.mean(1)

obs,pred = grouped_auc(y)
print(f"\nobserved grouped pooled AUC = {obs:.4f}")

# ---- 1. permutation null: shuffle labels BETWEEN clusters (keeps cluster structure)
rng=np.random.default_rng(7)
cls=np.array(sorted(set(g)))
t0=time.time(); null=[]
for k in range(200):
    perm=rng.permutation(len(y))          # full label permutation
    a,_=grouped_auc(y[perm], reps=2)
    null.append(a)
null=np.array(null)
print(f"permutation null ({len(null)} perms, {time.time()-t0:.0f}s): "
      f"mean {null.mean():.3f}, 2.5-97.5% {np.percentile(null,2.5):.3f}-{np.percentile(null,97.5):.3f}")
p_two = (np.sum(np.abs(null-0.5) >= abs(obs-0.5))+1)/(len(null)+1)
print(f"   two-sided p for 'differs from chance': {p_two:.3f}")

# ---- 2. delete-one-cluster jackknife on the pooled prediction
jk=[]
for c in cls:
    k=g!=c
    if len(set(y[k]))>1: jk.append(roc_auc_score(y[k],pred[k]))
jk=np.array(jk); n=len(jk)
jk_mean=jk.mean(); se=np.sqrt((n-1)/n*np.sum((jk-jk_mean)**2))
print(f"\ndelete-one-cluster jackknife: {obs:.3f}  SE {se:.3f}  "
      f"95% {obs-1.96*se:.3f}-{obs+1.96*se:.3f}  (clusters used {n})")

# ---- 3. percentile cluster bootstrap for comparison
idx={c:np.where(g==c)[0] for c in cls}; bs=[]
for _ in range(2000):
    kk=np.concatenate([idx[c] for c in rng.choice(cls,len(cls),replace=True)])
    if len(set(y[kk]))>1: bs.append(roc_auc_score(y[kk],pred[kk]))
bs=np.array(bs)
print(f"percentile cluster bootstrap: 95% {np.percentile(bs,2.5):.3f}-{np.percentile(bs,97.5):.3f}")

json.dump({"obs":float(obs),"perm_lo":float(np.percentile(null,2.5)),
  "perm_hi":float(np.percentile(null,97.5)),"p_two":float(p_two),
  "jk_se":float(se),"jk_lo":float(obs-1.96*se),"jk_hi":float(obs+1.96*se),
  "boot_lo":float(np.percentile(bs,2.5)),"boot_hi":float(np.percentile(bs,97.5))},
  open(os.path.join(OUT,"robust.json"),"w"),indent=1)
