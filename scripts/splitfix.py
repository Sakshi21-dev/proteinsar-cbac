#!/usr/bin/env python3
"""Usage: python3 splitfix.py SRC OUT"""
import pandas as pd, numpy as np, collections
from sklearn.model_selection import StratifiedGroupKFold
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
cl=pd.read_csv(U_("09457563-clusters_30.csv"))
m=d3.merge(chem,on=["protein","pocket_id"]).sort_values(["druggability","volume","pocket_id"],ascending=[False,False,True])
b=m.groupby("protein",as_index=False).first(); b["y"]=((b.hydrophobic-b.charged)>0).astype(int)
df=b.merge(cl,on="protein"); y=df.y.values; g=df.cluster.values; X=np.zeros((len(y),1))
for shuffle,label in ((False,"shuffle=False (as published)"),(True,"shuffle=True (fixed)")):
    sigs=[]
    for s in range(42,47):
        kw=dict(shuffle=shuffle); kw.update(random_state=s) if shuffle else None
        for f,(tr,te) in enumerate(StratifiedGroupKFold(5,**kw).split(X,y,groups=g)):
            sigs.append((f,len(te),hash(tuple(sorted(te)))))
    byfold=collections.defaultdict(set)
    for f,n,h in sigs: byfold[f].add(h)
    dup=sum(1 for f in byfold if len(byfold[f])<5)
    print(f"{label:30s} distinct partitions {len({h for _,_,h in sigs}):2d}/25   folds identical across all repeats: {dup}")
    print("   per fold, distinct partitions across 5 repeats:", {f:len(byfold[f]) for f in sorted(byfold)})
