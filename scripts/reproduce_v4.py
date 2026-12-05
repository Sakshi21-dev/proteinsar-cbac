#!/usr/bin/env python3
"""
Reproduce every headline number in the v4 manuscript, from the source files.

Usage:
    python3 reproduce_v4.py INPUT_DIR OUT_DIR

INPUT_DIR must contain:
    pocket_chemistry.csv
    enriched_pocket_descriptors_3tool.csv
    spectral_features.csv
    clusters_30.csv
    P2_entry_to_uniprot.csv
    protein_SAR_matrix.csv
    ligand_validation_per_entry.csv      (from ligand_validation.py)

Writes reproduce_v4_report.txt and prints PASS/FAIL against the published values.
Reads only; writes only into OUT_DIR.
"""
import sys, os, csv, math, collections
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

IN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
P = lambda f: os.path.join(IN, f)
LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(s)
def chk(label, got, exp, tol):
    ok = abs(got - exp) <= tol
    say(f"  [{'PASS' if ok else 'FAIL'}] {label:46s} got {got:8.3f}  published {exp:8.3f}  (tol {tol})")
    return ok

chem = pd.read_csv(P("pocket_chemistry.csv"))
d3   = pd.read_csv(P("enriched_pocket_descriptors_3tool.csv"))
spec = pd.read_csv(P("spectral_features.csv"))
cl   = pd.read_csv(P("clusters_30.csv"))
up   = pd.read_csv(P("P2_entry_to_uniprot.csv"))
val  = pd.read_csv(P("ligand_validation_per_entry.csv"))
M    = pd.read_csv(P("protein_SAR_matrix.csv"))

say("="*78); say(" Reproduction of v4 headline numbers"); say("="*78)
results = []

# ---------- 1. Effective sample size ----------
say("\n1. EFFECTIVE SAMPLE SIZE (Kish)")
def kish(s):
    v = s.value_counts().values
    return v.sum()**2 / (v**2).sum()
results.append(chk("retrieved arm n_eff", kish(cl.cluster), 12.1, 0.2))
results.append(chk("retrieved arm clusters", cl.cluster.nunique(), 140, 0))
results.append(chk("retrieved arm entries", len(cl), 2222, 0))

# ---------- 2. Ligand validation ----------
say("\n2. LIGAND-SITE VALIDATION")
ok = val[val.dca.notna()]
results.append(chk("entries evaluated", len(ok), 1927, 0))
for lbl, col, exp in (("DCA<=4 top-1 (%)","dca",62.0),("DCA<=4 top-3 (%)","dca_top3",78.2),
                      ("DCC<=4 top-1 (%)","dcc",41.8)):
    v = pd.to_numeric(ok[col], errors="coerce")
    results.append(chk(lbl, (v <= 4).sum()/len(ok)*100, exp, 0.6))
results.append(chk("median DCA (A)", pd.to_numeric(ok.dca).median(), 2.29, 0.05))

# ---------- 3. Prediction, all vs ligand-validated ----------
say("\n3. PREDICTION (this step takes a few minutes)")
m = d3.merge(chem, on=["protein","pocket_id"]).sort_values(
        ["druggability","volume","pocket_id"], ascending=[False,False,True])
best = m.groupby("protein", as_index=False).first()
best["y"] = ((best.hydrophobic - best.charged) > 0).astype(int)
df = (best.merge(spec, on="protein").merge(cl, on="protein")
          .merge(val[["pdb","dca"]], left_on="protein", right_on="pdb", how="left"))
df["validated"] = pd.to_numeric(df.dca, errors="coerce") <= 4
FEAT = [c for c in spec.columns if c != "protein"]

def analyse(sub, label, exp_rand, exp_grp, exp_look):
    X, y, g = sub[FEAT].values, sub.y.values, sub.cluster.values
    a = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        p = RandomForestClassifier(200, max_depth=6, random_state=42, n_jobs=-1).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        if len(set(y[te])) > 1: a.append(roc_auc_score(y[te], p))
    r1 = chk(f"{label}: random CV AUC", float(np.mean(a)), exp_rand, 0.02)
    Pm = np.zeros((len(y), 5))
    for i, s in enumerate(range(42, 47)):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups=g):
            Pm[te,i] = RandomForestClassifier(200, max_depth=6, random_state=42, n_jobs=-1).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    r2 = chk(f"{label}: grouped pooled AUC", roc_auc_score(y, Pm.mean(1)), exp_grp, 0.03)
    s = pd.Series(y, index=g); tot = s.groupby(level=0).sum(); cnt = s.groupby(level=0).count()
    loo = [(tot[gi]-yi)/(cnt[gi]-1) if cnt[gi] > 1 else s.mean() for gi, yi in zip(g, y)]
    r3 = chk(f"{label}: cluster-majority AUC", roc_auc_score(y, loo), exp_look, 0.02)
    return [r1, r2, r3]

results += analyse(df.reset_index(drop=True), "all entries", 0.895, 0.603, 0.875)
results += analyse(df[df.validated].reset_index(drop=True), "ligand-validated", 0.927, 0.453, 0.896)

# ---------- 4. Silhouette collapse ----------
say("\n4. SILHOUETTE COLLAPSE")
Mx = M.merge(up[["pdb","uniprot_chain_used"]], left_on="protein", right_on="pdb", how="left")
Mx["acc"] = Mx.uniprot_chain_used.fillna("").replace("", np.nan).fillna("UNMAPPED_"+Mx.protein)
F = [c for c in M.columns if c != "protein"]
GEO = [c for c in F if c.startswith(("pocket_","mean_pocket_"))]
SPEC = [c for c in F if c not in GEO]
def sil(d, cols, k):
    X = StandardScaler().fit_transform(d[cols].values)
    Z = PCA(n_components=min(8, X.shape[1]), random_state=42).fit_transform(X)
    return silhouette_score(Z, KMeans(k, n_init=20, max_iter=500, random_state=42).fit_predict(Z))
prot = Mx.groupby("acc")[F].median().reset_index()
for nm, cols, e_entry, e_prot in (("all 33", F, 0.292, 0.150),
                                  ("geometry", GEO, 0.211, 0.166),
                                  ("spectral+length", SPEC, 0.460, 0.131)):
    results.append(chk(f"{nm}: entry silhouette", sil(Mx, cols, 10), e_entry, 0.01))
    results.append(chk(f"{nm}: protein silhouette", sil(prot, cols, 10), e_prot, 0.01))

say("\n" + "="*78)
say(f" {sum(results)}/{len(results)} checks PASSED")
say("="*78)
open(os.path.join(OUT, "reproduce_v4_report.txt"), "w").write("\n".join(LOG) + "\n")
sys.exit(0 if all(results) else 1)
