#!/usr/bin/env python3
"""
Resampling intervals for the ESM-2 embedding arm, so it carries the same uncertainty
quantification as the spectral arm. Uses the identical grouped protocol, permutation
scheme, jackknife and cluster bootstrap as robust.py -- only the feature matrix differs.

Usage: python3 esm_intervals.py SRC OUT
Needs: OUT/t2dm_esm2_t12_35M.npz  (written by esm_t2dm_v2.py)
       OUT/ligand_validation_per_entry.csv
       SRC/pocket_chemistry.csv, SRC/enriched_pocket_descriptors_3tool.csv
       clusters_30.csv (searched in SRC/t2dm_results/audit_v1/, OUT/, SRC/)
Writes: OUT/esm_robust.json
Runtime ~5-10 min on CPU.
"""
import sys, os, json, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

SRC, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
P = lambda f: os.path.join(SRC, f)

def find(*c):
    for x in c:
        if os.path.exists(x): return x
    sys.exit("not found: " + " | ".join(c))

z = np.load(find(os.path.join(OUT, "t2dm_esm2_t12_35M.npz")), allow_pickle=True)
emb = pd.DataFrame(z["E"]); emb.insert(0, "protein", [str(i) for i in z["ids"]])
emb.columns = ["protein"] + [f"esm{i}" for i in range(z["E"].shape[1])]

chem = pd.read_csv(P("pocket_chemistry.csv"))
d3   = pd.read_csv(P("enriched_pocket_descriptors_3tool.csv"))
cl   = pd.read_csv(find(os.path.join(SRC, "t2dm_results", "audit_v1", "clusters_30.csv"),
                        os.path.join(OUT, "clusters_30.csv"), P("clusters_30.csv")))
val  = pd.read_csv(find(os.path.join(OUT, "ligand_validation_per_entry.csv"),
                        P("ligand_validation_per_entry.csv")))

m = d3.merge(chem, on=["protein", "pocket_id"]).sort_values(
      ["druggability", "volume", "pocket_id"], ascending=[False, False, True])
b = m.groupby("protein", as_index=False).first()
b["y"] = ((b.hydrophobic - b.charged) > 0).astype(int)
df = (b.merge(emb, on="protein").merge(cl, on="protein")
        .merge(val[["pdb", "dca"]], left_on="protein", right_on="pdb", how="left"))
df = df[pd.to_numeric(df.dca, errors="coerce") <= 4].reset_index(drop=True)

FEAT = [c for c in emb.columns if c != "protein"]
X, y, g = df[FEAT].values, df.y.values, df.cluster.values
n_eff = len(y) ** 2 / sum(v ** 2 for v in pd.Series(g).value_counts())
print(f"ESM validated subset: n={len(y)} clusters={len(set(g))} n_eff={n_eff:.1f} "
      f"features={len(FEAT)}")

def grouped_auc(yy, reps=5):
    Pm = np.zeros((len(yy), reps))
    for i, s in enumerate(range(42, 42 + reps)):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, yy, groups=g):
            Pm[te, i] = RandomForestClassifier(200, max_depth=6, random_state=42, n_jobs=2)\
                          .fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(yy, Pm.mean(1)), Pm.mean(1)

obs, pred = grouped_auc(y)
print(f"\nobserved grouped pooled AUC = {obs:.4f}")

# 1. permutation null -- identical scheme to robust.py
rng = np.random.default_rng(7)
cls = np.array(sorted(set(g)))
t0, null = time.time(), []
for k in range(200):
    a, _ = grouped_auc(y[rng.permutation(len(y))], reps=2)
    null.append(a)
    if (k + 1) % 50 == 0: print(f"  {k+1}/200 permutations  {time.time()-t0:.0f}s", flush=True)
null = np.array(null)
p_two = (np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / (len(null) + 1)
print(f"permutation null: mean {null.mean():.3f}, "
      f"2.5-97.5% {np.percentile(null,2.5):.3f}-{np.percentile(null,97.5):.3f}")
print(f"   two-sided p for 'differs from chance': {p_two:.3f}")

# 2. delete-one-cluster jackknife
jk = [roc_auc_score(y[g != c], pred[g != c]) for c in cls if len(set(y[g != c])) > 1]
jk = np.array(jk); nj = len(jk)
se = np.sqrt((nj - 1) / nj * np.sum((jk - jk.mean()) ** 2))
print(f"\ndelete-one-cluster jackknife: {obs:.3f}  SE {se:.3f}  "
      f"95% {obs-1.96*se:.3f}-{obs+1.96*se:.3f}  (clusters used {nj})")

# 3. percentile cluster bootstrap
idx = {c: np.where(g == c)[0] for c in cls}; bs = []
for _ in range(2000):
    kk = np.concatenate([idx[c] for c in rng.choice(cls, len(cls), replace=True)])
    if len(set(y[kk])) > 1: bs.append(roc_auc_score(y[kk], pred[kk]))
bs = np.array(bs)
print(f"percentile cluster bootstrap: 95% "
      f"{np.percentile(bs,2.5):.3f}-{np.percentile(bs,97.5):.3f}")

out = os.path.join(OUT, "esm_robust.json")
json.dump({"arm": "esm2_t12_35M_validated", "n": int(len(y)),
           "clusters": int(len(cls)), "n_eff": float(n_eff), "obs": float(obs),
           "perm_mean": float(null.mean()),
           "perm_lo": float(np.percentile(null, 2.5)),
           "perm_hi": float(np.percentile(null, 97.5)), "p_two": float(p_two),
           "jk_se": float(se), "jk_lo": float(obs - 1.96 * se),
           "jk_hi": float(obs + 1.96 * se),
           "boot_lo": float(np.percentile(bs, 2.5)),
           "boot_hi": float(np.percentile(bs, 97.5))}, open(out, "w"), indent=1)
print(f"\n-> {out}")
print("\n(spectral arm for comparison: obs 0.453, jackknife 0.280-0.625, "
      "bootstrap 0.294-0.610, permutation p 0.010)")
