#!/usr/bin/env python3
"""Usage: python3 cis.py SRC OUT"""
import numpy as np, pandas as pd, json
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

chem=pd.read_csv(U_("da2ec643-pocket_chemistry.csv")); d3=pd.read_csv(U_("db5a7c56-enriched_pocket_descriptors_3tool.csv"))
spec=pd.read_csv(U_("bda9cb14-spectral_features.csv")); cl=pd.read_csv(U_("09457563-clusters_30.csv"))
val=pd.read_csv(U_("4f363f3b-ligand_validation_per_entry.csv"))
m=d3.merge(chem,on=["protein","pocket_id"]).sort_values(["druggability","volume","pocket_id"],ascending=[False,False,True])
b=m.groupby("protein",as_index=False).first(); b["y"]=((b.hydrophobic-b.charged)>0).astype(int)
df=b.merge(spec,on="protein").merge(cl,on="protein").merge(val[["pdb","dca"]],left_on="protein",right_on="pdb",how="left")
df["validated"]=pd.to_numeric(df.dca,errors="coerce")<=4
FEAT=[c for c in spec.columns if c!="protein"]
rng=np.random.default_rng(20261204)

def boot(y,p,g,n=2000):
    cls=np.array(sorted(set(g))); idx={c:np.where(g==c)[0] for c in cls}; out=[]
    for _ in range(n):
        k=np.concatenate([idx[c] for c in rng.choice(cls,len(cls),replace=True)])
        if len(set(y[k]))>1: out.append(roc_auc_score(y[k],p[k]))
    return float(np.percentile(out,2.5)), float(np.percentile(out,97.5))

res={}
for lab,sub in (("all",df),("validated",df[df.validated])):
    sub=sub.reset_index(drop=True); X=sub[FEAT].values; y=sub.y.values; g=sub.cluster.values
    pr=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
        pr[te]=RandomForestClassifier(200,max_depth=6,random_state=42,n_jobs=-1).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    P=np.zeros((len(y),5))
    for i,s in enumerate(range(42,47)):
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,y,groups=g):
            P[te,i]=RandomForestClassifier(200,max_depth=6,random_state=42,n_jobs=-1).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    pg=P.mean(1)
    sr=pd.Series(y,index=g); tot=sr.groupby(level=0).sum(); cnt=sr.groupby(level=0).count()
    lo=np.array([(tot[k]-yi)/(cnt[k]-1) if cnt[k]>1 else sr.mean() for k,yi in zip(g,y)])
    res[lab]={"n":int(len(y)),"clusters":int(len(set(g))),
      "random":[roc_auc_score(y,pr)]+list(boot(y,pr,g)),
      "grouped":[roc_auc_score(y,pg)]+list(boot(y,pg,g)),
      "lookup":[roc_auc_score(y,lo)]+list(boot(y,lo,g))}
    print(lab, {k:(np.round(v,3).tolist() if isinstance(v,list) else v) for k,v in res[lab].items()})
json.dump(res,open(os.path.join(OUT,"pred_cis.json"),"w"),indent=1)
