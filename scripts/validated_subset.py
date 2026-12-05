#!/usr/bin/env python3
"""Usage: python3 validated_subset.py SRC OUT"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import re
import sys, os, glob as _glob
SRC, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
def U_(name):
    """Resolve a data file by name, ignoring any upload-id prefix."""
    base = re.sub(r"^[0-9a-f]{6,10}-", "", os.path.basename(name))
    for c in (os.path.join(SRC, base), os.path.join(OUT, base),
              os.path.join(SRC, "t2dm_results", "audit_v1", base)):
        if os.path.exists(c): return c
    hits = _glob.glob(os.path.join(SRC, "**", base), recursive=True)
    if hits: return hits[0]
    sys.exit(f"not found anywhere under {SRC} or {OUT}: {base}")

chem=pd.read_csv(U_("da2ec643-pocket_chemistry.csv"))
d3=pd.read_csv(U_("db5a7c56-enriched_pocket_descriptors_3tool.csv"))
spec=pd.read_csv(U_("bda9cb14-spectral_features.csv"))
cl=pd.read_csv(U_("09457563-clusters_30.csv"))
val=pd.read_csv(U_("4f363f3b-ligand_validation_per_entry.csv"))

m=d3.merge(chem,on=["protein","pocket_id"])
m=m.sort_values(["druggability","volume","pocket_id"],ascending=[False,False,True])
best=m.groupby("protein",as_index=False).first()
best["delta"]=best.hydrophobic-best.charged
best["y"]=(best.delta>0).astype(int)

df=best.merge(spec,on="protein").merge(cl,on="protein").merge(
    val[["pdb","dca","dca_top3","rank_best_dca"]],left_on="protein",right_on="pdb",how="left")
df["validated"]=df.dca.notna() & (pd.to_numeric(df.dca,errors="coerce")<=4)
FEAT=[c for c in spec.columns if c!="protein"]
print(f"total {len(df)}  validated {df.validated.sum()}  prevalence all {df.y.mean():.3f} "
      f"validated {df[df.validated].y.mean():.3f}")

def kish(g):
    v=g.value_counts().values; return v.sum()**2/(v**2).sum()

def run(sub,label):
    X=sub[FEAT].values; y=sub.y.values; g=sub.cluster.values
    out={}
    # random CV
    a=[]
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
        p=RandomForestClassifier(200,max_depth=6,random_state=42,n_jobs=-1).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        if len(set(y[te]))>1: a.append(roc_auc_score(y[te],p))
    out["random"]=np.mean(a)
    # grouped CV, 5 repeats
    a=[]
    for s in range(42,47):
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,y,groups=g):
            if len(set(y[te]))<2: continue
            p=RandomForestClassifier(200,max_depth=6,random_state=42,n_jobs=-1).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
            a.append(roc_auc_score(y[te],p))
    out["grouped_mean"]=np.mean(a); out["grouped_sd"]=np.std(a,ddof=1); out["nfold"]=len(a)
    # leave-one-out cluster-majority baseline (no sequence information)
    s=pd.Series(y,index=g); tot=s.groupby(level=0).sum(); cnt=s.groupby(level=0).count()
    loo=[(tot[gi]-yi)/(cnt[gi]-1) if cnt[gi]>1 else s.mean() for gi,yi in zip(g,y)]
    out["cluster_lookup"]=roc_auc_score(y,loo)
    out["n"]=len(sub); out["clusters"]=len(set(g)); out["kish"]=kish(pd.Series(g))
    print(f"{label:26s} n={out['n']:5d} clus={out['clusters']:4d} kish={out['kish']:5.1f} | "
          f"randomCV {out['random']:.3f} | grouped {out['grouped_mean']:.3f}+-{out['grouped_sd']:.3f} "
          f"({out['nfold']} folds) | cluster-lookup {out['cluster_lookup']:.3f}")
    return out

print()
r_all=run(df,"ALL entries")
r_val=run(df[df.validated].reset_index(drop=True),"LIGAND-VALIDATED only")
r_non=run(df[~df.validated].reset_index(drop=True),"NOT validated")
