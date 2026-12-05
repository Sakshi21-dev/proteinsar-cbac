#!/usr/bin/env python3
"""Usage: python3 silhouette.py SRC OUT"""
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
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

M=pd.read_csv(U_("ce3dd5cf-protein_SAR_matrix.csv"))
up=pd.read_csv(U_("db299d9a-P2_entry_to_uniprot.csv"))
core=set(open("/home/claude/rerun/arm_core_entries.txt").read().split())
up["acc"]=up.uniprot_chain_used.fillna("").replace("",np.nan)
M=M.merge(up[["pdb","acc"]],left_on="protein",right_on="pdb",how="left")
M["acc"]=M.acc.fillna("UNMAPPED_"+M.protein)
FEAT=[c for c in M.columns if c not in ("protein","pdb","acc")]
GEO=[c for c in FEAT if c.startswith(("pocket_","mean_pocket_"))]
SPEC=[c for c in FEAT if c not in GEO]
print(f"matrix {M.shape}  features {len(FEAT)} (geometry {len(GEO)}, spectral+length {len(SPEC)})")

def sil(df,cols,k,seed=42):
    if len(df)<k+2: return np.nan,None
    X=StandardScaler().fit_transform(df[cols].values)
    Z=PCA(n_components=min(8,X.shape[1]),random_state=seed).fit_transform(X)
    lab=KMeans(k,n_init=20,max_iter=500,random_state=seed).fit_predict(Z)
    return silhouette_score(Z,lab),lab

def arm(df,label):
    prot=df.groupby("acc")[FEAT].median().reset_index()
    kE,kP=10,min(10,max(2,len(prot)//3))
    print(f"\n{label}: {len(df)} entries, {len(prot)} proteins   (k={kE} entry, k={kP} protein)")
    rows=[]
    for name,cols in (("all 33 features",FEAT),("pocket geometry only",GEO),("spectral + length only",SPEC)):
        se,le=sil(df,cols,kE); sp,_=sil(prot,cols,kP)
        rows.append((name,se,sp))
        print(f"   {name:24s} entry {se:6.3f}   protein {sp:6.3f}   collapse {se-sp:+.3f}")
    se,le=sil(df,FEAT,kE)
    if le is not None:
        print(f"   ARI(groups, protein identity) = {adjusted_rand_score(le, df.acc.values):.3f}")
    return rows

arm(M,"RETRIEVED arm")
arm(M[M.protein.isin(core)].reset_index(drop=True),"CURATED CORE arm")
