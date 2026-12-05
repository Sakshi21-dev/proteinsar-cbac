#!/usr/bin/env python3
"""
BioLiP controls v3. Correct endpoint + a leakage check on the structural features.
Usage: python3 biolip_controls_v3.py SRC OUT [--endpoint COL]
"""
import sys, os, argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--endpoint", default="heteroatom_proximity_pairs_le_3p5A")
A = ap.parse_args()
SRC, OUT = os.path.expanduser(A.src), os.path.expanduser(A.out)
os.makedirs(OUT, exist_ok=True); L = []
def say(s=""):
    print(s, flush=True); L.append(str(s))

MD = os.path.join(SRC, "structural_validation", "structural_modelling_matrix_v3_1")
coh = pd.read_csv(os.path.join(SRC, "structural_validation",
      "ProteinSAR_structural_validation_cohort_v1",
      "ProteinSAR_structural_validation_primary_non_covalent_cohort_v1.csv"), low_memory=False)
fa = pd.read_csv(os.path.join(MD, "primary_existing_test_fold_assignments.csv"))
E  = np.load(os.path.join(MD, "primary_X_esm_whole.npy"))
Esite = np.load(os.path.join(MD, "primary_X_esm_site.npy"))
X  = np.load(os.path.join(MD, "primary_X_structural.npy"))

say("="*78); say(" BioLiP controls v3"); say("="*78)
say(f"\nendpoint column: {A.endpoint}")
y = pd.to_numeric(coh[A.endpoint], errors="coerce").values
say(f"   mean {np.nanmean(y):.3f}  median {np.nanmedian(y):.1f}  max {np.nanmax(y):.0f}")
say(f"\n'y' column: min {coh.y.min()} max {coh.y.max()} mean {coh.y.mean():.4f} "
    f"distinct {coh.y.nunique()}  -> {'BINARY' if coh.y.nunique()<=2 else 'continuous'}")
say(f"   spearman(y, {A.endpoint}) = {spearmanr(coh.y, y).statistic:.3f}")

# ---- leakage check ----
say("\n### LEAKAGE CHECK: structural features vs endpoint")
Xs = np.asarray(X, dtype=float)
cors = np.array([abs(spearmanr(Xs[:, j], y).statistic) for j in range(Xs.shape[1])])
cors = np.nan_to_num(cors)
top = np.argsort(-cors)[:8]
say(f"   highest |spearman| of a single structural feature with the endpoint:")
for j in top:
    say(f"      column index {j:3d}   |rho| = {cors[j]:.4f}")
say(f"   features with |rho| > 0.99: {(cors>0.99).sum()}   > 0.95: {(cors>0.95).sum()}")
r2 = Ridge(alpha=1.0).fit(StandardScaler().fit_transform(Xs), y)
pred_in = r2.predict(StandardScaler().fit_transform(Xs))
say(f"   in-sample ridge on all 148: rho {spearmanr(y,pred_in).statistic:.4f} "
    f"MAE {np.mean(np.abs(y-pred_in)):.4f}")

# ---- grouping ----
f30 = fa[np.isclose(fa.identity, 0.3)].drop_duplicates(subset=["benchmark_row"])
g = coh[["benchmark_row"]].merge(f30[["benchmark_row","cluster_rep"]], on="benchmark_row", how="left")
keep = np.isfinite(y) & g.cluster_rep.notna().values
y = y[keep]; grp = g.cluster_rep.values[keep].astype(str)
E, Esite, Xs = E[keep], Esite[keep], Xs[keep]
v = pd.Series(grp).value_counts().values
say(f"\n### {len(y)} records, {len(v)} clusters, Kish n_eff {v.sum()**2/(v**2).sum():.1f}, "
    f"largest {v.max()/len(y)*100:.1f}%")
say(f"   cluster size distribution: median {np.median(v):.0f}, "
    f"singletons {(v==1).sum()}, max {v.max()}")

def cv(F, label):
    F = StandardScaler().fit_transform(F); o = {}
    for nm, sp in (("random", KFold(5, shuffle=True, random_state=42).split(F)),
                   ("grouped", GroupKFold(5).split(F, y, groups=grp))):
        p = np.zeros(len(y))
        for tr, te in sp: p[te] = Ridge(alpha=10.0).fit(F[tr], y[tr]).predict(F[te])
        o[nm] = (spearmanr(y, p).statistic, float(np.mean(np.abs(y-p))))
    say(f"   {label:24s} random rho {o['random'][0]:6.3f} MAE {o['random'][1]:7.3f}  |  "
        f"grouped rho {o['grouped'][0]:6.3f} MAE {o['grouped'][1]:7.3f}  |  "
        f"drop {o['random'][0]-o['grouped'][0]:+.3f}")

say("\n### Random vs grouped")
cv(E, "ESM whole (480)"); cv(Esite, "ESM site (480)"); cv(Xs, "structural (148)")
s = pd.Series(y, index=grp); tot, cnt = s.groupby(level=0).sum(), s.groupby(level=0).count()
loo = np.array([(tot[k]-yi)/(cnt[k]-1) if cnt[k] > 1 else s.mean() for k, yi in zip(grp, y)])
say(f"   {'cluster-identity LOO':24s} rho {spearmanr(y,loo).statistic:6.3f} "
    f"MAE {np.mean(np.abs(y-loo)):7.3f}   (no features)")

say("\n### Silhouette, record vs cluster level")
def sil(F, k=10):
    Z = PCA(n_components=8, random_state=42).fit_transform(StandardScaler().fit_transform(F))
    return silhouette_score(Z, KMeans(k, n_init=10, random_state=42).fit_predict(Z))
for nm, F in (("structural", Xs), ("ESM whole", E)):
    d = pd.DataFrame(F); d["g"] = grp
    a, b = sil(F), sil(d.groupby("g").median().values)
    say(f"   {nm:12s} record {a:.3f}   cluster {b:.3f}   collapse {a-b:+.3f}")
say("\n"+"="*78)
open(os.path.join(OUT, "biolip_controls_v3_report.txt"), "w").write("\n".join(L)+"\n")
