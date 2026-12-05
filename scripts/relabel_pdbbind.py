#!/usr/bin/env python3
"""
Relabel the 2,000 external PDBbind complexes with the INTERNAL labelling rule, so the
external test measures the target the model was trained on.

The problem
-----------
pdbbind_benchmark_v2.py classifies residues with

    HYDROPHOBIC_AA = set('ACFILMVWY')   # comment says "same as your pipeline"
    CHARGED_AA     = set('DERKH')

The internal pipeline does not do that. pocket_chemistry.py defines

    hydrophobic = {ALA, VAL, LEU, ILE, MET, PRO}
    aromatic    = {PHE, TYR, TRP}
    polar       = {SER, THR, ASN, GLN}
    charged     = {ASP, GLU, LYS, ARG, HIS}      (GLY and CYS unclassified)

and pharmacophore_predictor.py sets the label to hydrophobic_prop > charged_prop, with
aromatic a separate class. So F, W and Y count as hydrophobic externally but not
internally, C counts as hydrophobic externally and in no class internally, and P counts
as hydrophobic internally but in no class externally. CHARGED happens to agree.

Applied to the T2DM pockets themselves the two definitions disagree on 24.5% of entries
and give prevalences of 0.470 and 0.715; the external set was reported at 0.828. An AUC
computed across that mismatch measures a different task, not a failure to transfer.

The model's predictions do not depend on the label, so nothing is retrained here: this
recomputes the label only and recombines it with the stored pred_prob.

Usage
-----
    python3 relabel_pdbbind.py RESULTS_CSV PDBBIND_DIR OUT [--radius 6.0]

    RESULTS_CSV   pdbbind_benchmark_results_v2.csv   (pdb_id, pred_prob, true_class)
    PDBBIND_DIR   e.g. ~/dataset, holding <pdbid>/<pdbid>_protein.mol2 and _ligand.mol2
    OUT           writable output directory

Writes OUT/pdbbind_relabelled.csv and OUT/pdbbind_external_matched.json.
"""
import sys, os, json, glob, argparse
import numpy as np, pandas as pd

# ---------------------------------------------------------------------------
# INTERNAL residue classes -- these must reproduce pocket_chemistry.csv.
# Taken from the pipeline that generated that file.
# Verbatim from ~/PROTEIN_SAR/scripts/pocket_chemistry.py lines 6-9, the script that
# generated pocket_chemistry.csv. GLY and CYS fall in no class, as there.
HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "MET", "PRO"}
AROMATIC    = {"PHE", "TYR", "TRP"}
POLAR       = {"SER", "THR", "ASN", "GLN"}
CHARGED     = {"ASP", "GLU", "LYS", "ARG", "HIS"}
# The label compares the HYDROPHOBIC column against the CHARGED column only.
# AROMATIC is NOT folded into hydrophobic, and HIS is NOT folded into charged.
# ---------------------------------------------------------------------------

THREE = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS",
         "MET","PHE","PRO","SER","THR","TRP","TYR","VAL"}
# mol2 residue names can carry a number suffix and HIS protonation variants
ALIAS = {"HID":"HIS","HIE":"HIS","HIP":"HIS","CYX":"CYS","CYM":"CYS",
         "ASH":"ASP","GLH":"GLU","LYN":"LYS","MSE":"MET"}

def read_mol2_atoms(path):
    """Return (coords Nx3, resnames N, elements N) from a mol2 ATOM block."""
    xyz, res, el = [], [], []
    inblock = False
    with open(path, errors="ignore") as fh:
        for line in fh:
            t = line.strip()
            if t.startswith("@<TRIPOS>"):
                inblock = t == "@<TRIPOS>ATOM"
                continue
            if not inblock or not t:
                continue
            f = t.split()
            if len(f) < 6:
                continue
            try:
                x, y, z = float(f[2]), float(f[3]), float(f[4])
            except ValueError:
                continue
            atype = f[5]
            elem = atype.split(".")[0].upper()
            rname = ""
            if len(f) >= 8:
                rname = "".join(c for c in f[7] if c.isalpha()).upper()
            xyz.append((x, y, z)); res.append(rname); el.append(elem)
    return np.array(xyz, float), np.array(res, object), np.array(el, object)

def norm_res(r):
    r = (r or "").upper()
    r = ALIAS.get(r, r)
    return r if r in THREE else None

def classify(path_prot, path_lig, radius):
    pxyz, pres, pel = read_mol2_atoms(path_prot)
    lxyz, _, lel = read_mol2_atoms(path_lig)
    keep = lel != "H"
    if keep.sum() < 3:
        return None
    cen = lxyz[keep].mean(axis=0)
    heavy = pel != "H"
    if heavy.sum() == 0:
        return None
    d = np.linalg.norm(pxyz[heavy] - cen, axis=1)
    near = pres[heavy][d <= radius]
    names = [norm_res(r) for r in near]
    names = [n for n in names if n]
    if not names:
        return None
    # one count per residue type occurrence at atom level would over-count, so the
    # pipeline counts RESIDUES; mol2 lacks residue ids here, so count unique
    # (resname, rounded position) groups via the atom's own residue label index
    return names

def counts_from_resnames(names):
    c = dict(n_residues=len(names), hydrophobic=0, aromatic=0, polar=0, charged=0)
    for n in names:
        if n in HYDROPHOBIC: c["hydrophobic"] += 1
        elif n in AROMATIC:  c["aromatic"]   += 1
        elif n in POLAR:     c["polar"]      += 1
        elif n in CHARGED:   c["charged"]    += 1
    return c

def residue_level(path_prot, path_lig, radius):
    """Count RESIDUES, not atoms: group protein atoms by their mol2 subst_id."""
    xyz, res, el = [], [], []
    sub = []
    inblock = False
    with open(path_prot, errors="ignore") as fh:
        for line in fh:
            t = line.strip()
            if t.startswith("@<TRIPOS>"):
                inblock = t == "@<TRIPOS>ATOM"; continue
            if not inblock or not t: continue
            f = t.split()
            if len(f) < 8: continue
            try: x, y, z = float(f[2]), float(f[3]), float(f[4])
            except ValueError: continue
            el.append(f[5].split(".")[0].upper())
            sub.append(f[6])
            res.append("".join(c for c in f[7] if c.isalpha()).upper())
            xyz.append((x, y, z))
    if not xyz: return None
    xyz = np.array(xyz, float); el = np.array(el, object)
    sub = np.array(sub, object); res = np.array(res, object)
    lxyz, _, lel = read_mol2_atoms(path_lig)
    kl = lel != "H"
    if kl.sum() < 3: return None
    cen = lxyz[kl].mean(axis=0)
    kp = el != "H"
    d = np.linalg.norm(xyz[kp] - cen, axis=1)
    hit_sub = set(sub[kp][d <= radius])
    if not hit_sub: return None
    seen, names = set(), []
    for s_, r_ in zip(sub, res):
        if s_ in hit_sub and s_ not in seen:
            seen.add(s_)
            n = norm_res(r_)
            if n: names.append(n)
    return counts_from_resnames(names) if names else None

def find_pair(root, pid):
    p = os.path.join(root, pid.lower())
    prot = os.path.join(p, f"{pid.lower()}_protein.mol2")
    lig  = os.path.join(p, f"{pid.lower()}_ligand.mol2")
    if os.path.exists(prot) and os.path.exists(lig): return prot, lig
    pr = glob.glob(os.path.join(root, "**", f"{pid.lower()}*protein*.mol2"), recursive=True)
    lg = glob.glob(os.path.join(root, "**", f"{pid.lower()}*ligand*.mol2"), recursive=True)
    return (pr[0], lg[0]) if pr and lg else (None, None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_csv"); ap.add_argument("pdbbind_dir"); ap.add_argument("out")
    ap.add_argument("--radius", type=float, default=6.0)
    a = ap.parse_args()
    res_csv, root, out = map(os.path.expanduser, (a.results_csv, a.pdbbind_dir, a.out))
    os.makedirs(out, exist_ok=True)

    df = pd.read_csv(res_csv)
    print(f"{len(df)} complexes; classes: hydrophobic={sorted(HYDROPHOBIC)}")
    print(f"                           charged={sorted(CHARGED)}  "
          f"(aromatic and polar kept separate)\n")

    rows, missing = [], []
    for i, pid in enumerate(df.pdb_id.astype(str), 1):
        prot, lig = find_pair(root, pid)
        if prot is None:
            rows.append(None); missing.append(pid)
        else:
            try: rows.append(residue_level(prot, lig, a.radius))
            except Exception as e: rows.append(None); missing.append(f"{pid}:{type(e).__name__}")
        if i % 250 == 0: print(f"  {i}/{len(df)}", flush=True)

    ok = np.array([r is not None for r in rows])
    cnt = pd.DataFrame([r if r else dict(n_residues=np.nan, hydrophobic=np.nan,
                                         aromatic=np.nan, polar=np.nan, charged=np.nan)
                        for r in rows])
    d = pd.concat([df.reset_index(drop=True), cnt], axis=1)
    d["y_internal"] = np.where(ok, (d.hydrophobic > d.charged).astype(float), np.nan)
    d["y_external_defn"] = np.where(
        ok, ((d.hydrophobic + d.aromatic) > d.charged).astype(float), np.nan)
    d.to_csv(os.path.join(out, "pdbbind_relabelled.csv"), index=False)
    print(f"\nlabelled {int(ok.sum())} / {len(df)}"
          + (f"   ({len(missing)} unavailable, e.g. {', '.join(missing[:4])})" if missing else ""))

    from sklearn.metrics import roc_auc_score
    e = d[ok].copy(); rng = np.random.default_rng(7)
    res = {"n_labelled": int(ok.sum()), "radius": a.radius}
    print()
    for col, lab in [("y_internal", "INTERNAL rule (hydrophobic vs charged)"),
                     ("y_external_defn", "external defn (aromatics folded in)"),
                     ("true_class", "as the benchmark reported it")]:
        if col not in e.columns: continue
        yy = pd.to_numeric(e[col], errors="coerce")
        k = yy.notna() & e.pred_prob.notna()
        if yy[k].nunique() < 2:
            print(f"  {lab:40s}  single class, AUC undefined"); continue
        yv, pv = yy[k].values, e.pred_prob[k].values
        auc = roc_auc_score(yv, pv); prev = float(yv.mean())
        bs = [roc_auc_score(yv[ix], pv[ix]) for ix in
              (rng.integers(0, len(yv), len(yv)) for _ in range(2000))
              if yv[ix].min() != yv[ix].max()]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {lab:40s}  AUC {auc:.4f}  95% {lo:.3f}-{hi:.3f}  "
              f"prev {prev:.3f}  n {int(k.sum())}")
        res[col] = dict(auc=float(auc), lo=float(lo), hi=float(hi), prevalence=prev,
                        n=int(k.sum()), contains_half=bool(lo <= 0.5 <= hi))
    json.dump(res, open(os.path.join(out, "pdbbind_external_matched.json"), "w"), indent=1)
    print(f"\n-> {out}/pdbbind_relabelled.csv")
    print(f"-> {out}/pdbbind_external_matched.json")

if __name__ == "__main__":
    main()
