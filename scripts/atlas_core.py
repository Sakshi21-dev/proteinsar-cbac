#!/usr/bin/env python3
"""Usage: python3 atlas_core.py SRC OUT"""
import pandas as pd, numpy as np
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
up=pd.read_csv(U_("db299d9a-P2_entry_to_uniprot.csv"))
val=pd.read_csv(U_("4f363f3b-ligand_validation_per_entry.csv"))
core=set(open("/home/claude/rerun/arm_core_entries.txt").read().split())
up["stem"]=up.uniprot_name_chain_used.fillna("").str.split("_").str[0]

m=d3.merge(chem,on=["protein","pocket_id"])
cls=["hydrophobic","aromatic","polar","charged"]
m["tot"]=m[cls].sum(axis=1)
best=m.sort_values(["druggability","volume","pocket_id"],ascending=[False,False,True]).groupby("protein",as_index=False).first()
best=best.merge(up[["pdb","stem"]],left_on="protein",right_on="pdb",how="left")
best=best.merge(val[["pdb","dca"]],on="pdb",how="left")
best["validated"]=pd.to_numeric(best.dca,errors="coerce")<=4

def atlas(df,label):
    d=df[df.tot>0].copy()
    for c in cls: d[c+"_f"]=d[c]/d.tot
    per_entry={c:d[c+"_f"].mean()*100 for c in cls}
    pp=d.groupby("stem")[[c+"_f" for c in cls]].mean()
    per_prot={c:pp[c+"_f"].mean()*100 for c in cls}
    # bootstrap over proteins
    rng=np.random.default_rng(42); accs=pp.index.values; bs={c:[] for c in cls}
    for _ in range(2000):
        s=pp.loc[rng.choice(accs,len(accs),replace=True)]
        for c in cls: bs[c].append(s[c+"_f"].mean()*100)
    print(f"\n{label}:  {len(d)} entries, {d.stem.nunique()} proteins, "
          f"median {d.tot.median():.0f} lining residues")
    print(f"   {'class':12s}{'by entry':>10s}{'by protein':>12s}   95% CI (protein bootstrap)")
    for c in cls:
        lo,hi=np.percentile(bs[c],[2.5,97.5])
        print(f"   {c:12s}{per_entry[c]:9.1f}%{per_prot[c]:11.1f}%   {lo:5.1f} - {hi:4.1f}")

atlas(best,"RETRIEVED arm (all entries)")
atlas(best[best.protein.isin(core)],"CURATED CORE arm")
atlas(best[best.protein.isin(core) & best.validated],"CURATED CORE, ligand-validated")
print()
c=best[best.protein.isin(core)]
print("core arm composition by protein:")
print(c.groupby("stem").size().sort_values(ascending=False).to_string())
