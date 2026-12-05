#!/usr/bin/env python3
"""
ESM-2 embeddings for the T2DM sequences + the prediction analysis, repeated so the
generalisation claim does not rest on ISM alone.

v2 changes (v1 was killed by the OOM killer at ~1440/2222):
  * one sequence per forward pass -> no padding, no wasted O(L^2) attention on pad
    tokens. Peak memory is set by the single longest sequence, not by batch*longest.
  * sequences processed shortest-first, so the memory high-water mark arrives at the
    END of the run, when you already have almost everything checkpointed.
  * embeddings checkpointed to disk every CKPT sequences; rerunning resumes from the
    checkpoint instead of starting over.
  * torch.inference_mode() + explicit free each step; thread count capped (each
    torch thread carries its own workspace, which multiplies peak RSS under WSL).
  * prints peak RSS so the memory envelope is on the record.

Usage: python3 esm_t2dm_v2.py SRC OUT
CPU only. esm2_t12_35M_UR50D, 2,222 sequences, ~20-35 min at batch size 1.
"""
import sys, os, gc, time, resource, numpy as np, pandas as pd, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

SRC, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
CACHE   = os.path.join(OUT, "t2dm_esm2_t12_35M.npz")
PARTIAL = os.path.join(OUT, "t2dm_esm2_partial.npz")
MODEL   = "facebook/esm2_t12_35M_UR50D"
MAXLEN  = 1022          # ESM-2 context minus BOS/EOS
CKPT    = int(os.environ.get("ESM_CKPT", 25))      # checkpoint interval (sequences)
NTHREAD = int(os.environ.get("ESM_THREADS", 1))    # 1 = lowest memory

print("=" * 62)
print("esm_t2dm  VERSION 2  (batch size 1, checkpointed, resumable)")
print(f"  checkpoint every {CKPT} sequences | torch threads {NTHREAD}")
print("=" * 62, flush=True)

torch.set_num_threads(NTHREAD)
torch.set_grad_enabled(False)

def avail_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"): return int(ln.split()[1]) / 1048576
    except Exception: pass
    return float("nan")

def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576

def read_fasta(p):
    seqs, name, buf = {}, None, []
    for ln in open(p):
        if ln.startswith(">"):
            if name: seqs[name] = "".join(buf)
            name = ln[1:].strip().split()[0].lower()[:4]; buf = []
        else: buf.append(ln.strip())
    if name: seqs[name] = "".join(buf)
    return seqs

# ---------------------------------------------------------------- embeddings
if os.path.exists(CACHE):
    z = np.load(CACHE, allow_pickle=True)
    ids, E = [str(x) for x in z["ids"]], z["E"]
    print(f"loaded cached embeddings {E.shape}")
else:
    seqs = read_fasta(os.path.join(SRC, "protein_sequences.fasta"))
    seqs = {k: v for k, v in seqs.items() if v}
    print(f"{len(seqs)} sequences; longest {max(map(len, seqs.values()))} aa "
          f"(truncated to {MAXLEN})")
    print(f"RAM available to this container: {avail_gb():.1f} GB", flush=True)
    if avail_gb() < 2.5:
        print("  WARNING: under 2.5 GB available. Raise the WSL memory limit in\n"
              "  C:\\Users\\<you>\\.wslconfig  ->  [wsl2]  memory=12GB  swap=8GB\n"
              "  then 'wsl --shutdown' from PowerShell.", flush=True)

    done = {}
    if os.path.exists(PARTIAL):
        z = np.load(PARTIAL, allow_pickle=True)
        done = {str(k): v for k, v in zip(z["ids"], z["E"])}
        print(f"resuming: {len(done)} already embedded")

    todo = [(k, v) for k, v in seqs.items() if k not in done]
    todo.sort(key=lambda kv: len(kv[1]))          # shortest first
    print(f"{len(todo)} to go")

    backend = None
    try:
        from transformers import AutoTokenizer, AutoModel
        import transformers, logging
        transformers.logging.set_verbosity_error()   # the newly-initialised-head
        tok = AutoTokenizer.from_pretrained(MODEL)   # warning is expected: see note
        mdl = AutoModel.from_pretrained(MODEL).eval()
        backend = "hf"; print("backend: transformers")
    except Exception as e1:
        try:
            import esm
            mdl, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
            mdl.eval(); bc = alphabet.get_batch_converter()
            backend = "fair"; print("backend: fair-esm")
        except Exception as e2:
            sys.exit("Neither backend available.\n"
                     f"  transformers: {e1}\n  fair-esm: {e2}\n"
                     "Install one:  pip install transformers   OR   pip install fair-esm")

    def save_partial():
        k = list(done.keys())
        np.savez_compressed(PARTIAL, ids=np.array(k),
                            E=np.vstack([done[i] for i in k]).astype(np.float32))

    t0 = time.time()
    for n, (k, v) in enumerate(todo, 1):
        s = v[:MAXLEN]
        with torch.inference_mode():
            if backend == "hf":
                enc = tok(s, return_tensors="pt", truncation=True, max_length=MAXLEN + 2)
                out = mdl(**enc).last_hidden_state[0]        # (L+2, 480)
                vec = out[1:-1].mean(0).numpy().astype(np.float32)
            else:
                _, _, toks = bc([(k, s)])
                out = mdl(toks, repr_layers=[12])["representations"][12][0]
                vec = out[1:len(s) + 1].mean(0).numpy().astype(np.float32)
        done[k] = vec
        del out, vec
        if n % 25 == 0: gc.collect()
        if n % CKPT == 0 or n == len(todo):
            save_partial()
            el = time.time() - t0
            print(f"  {len(done)}/{len(seqs)}  len<={len(s)}  "
                  f"{el/n*(len(todo)-n)/60:5.1f} min left  peakRSS {rss_gb():.2f} GB",
                  flush=True)

    ids = sorted(done)
    E = np.vstack([done[i] for i in ids]).astype(np.float32)
    np.savez_compressed(CACHE, ids=np.array(ids), E=E)
    if os.path.exists(PARTIAL): os.remove(PARTIAL)
    print(f"embeddings {E.shape} -> {CACHE}   peakRSS {rss_gb():.2f} GB")

# ---------------------------------------------------------------- analysis
emb = pd.DataFrame(E); emb.insert(0, "protein", ids)
P = lambda f: os.path.join(SRC, f)

def find(*cands):
    for c in cands:
        if os.path.exists(c): return c
    sys.exit("not found: " + " | ".join(cands))

chem = pd.read_csv(P("pocket_chemistry.csv"))
d3   = pd.read_csv(P("enriched_pocket_descriptors_3tool.csv"))
cl   = pd.read_csv(find(os.path.join(SRC, "t2dm_results", "audit_v1", "clusters_30.csv"),
                        os.path.join(OUT, "clusters_30.csv"),
                        P("clusters_30.csv")))
val  = pd.read_csv(find(os.path.join(OUT, "ligand_validation_per_entry.csv"),
                        P("ligand_validation_per_entry.csv")))

m = d3.merge(chem, on=["protein", "pocket_id"]).sort_values(
      ["druggability", "volume", "pocket_id"], ascending=[False, False, True])
b = m.groupby("protein", as_index=False).first()
b["y"] = ((b.hydrophobic - b.charged) > 0).astype(int)
df = (b.merge(emb, on="protein").merge(cl, on="protein")
        .merge(val[["pdb", "dca"]], left_on="protein", right_on="pdb", how="left"))
df["validated"] = pd.to_numeric(df.dca, errors="coerce") <= 4
FEAT = [c for c in emb.columns if c != "protein"]
print(f"\njoined {len(df)} entries, validated {int(df.validated.sum())}, "
      f"{len(FEAT)} ESM features")

def run(sub, label):
    X, y, g = sub[FEAT].values, sub.y.values, sub.cluster.values
    a = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        p = RandomForestClassifier(200, max_depth=6, random_state=42, n_jobs=2)\
              .fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if len(set(y[te])) > 1: a.append(roc_auc_score(y[te], p))
    rand = float(np.mean(a))
    Pm = np.zeros((len(y), 5))
    for i, s in enumerate(range(42, 47)):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s)\
                        .split(X, y, groups=g):
            Pm[te, i] = RandomForestClassifier(200, max_depth=6, random_state=42, n_jobs=2)\
                          .fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    grp = roc_auc_score(y, Pm.mean(1))
    sr = pd.Series(y, index=g)
    tot, cnt = sr.groupby(level=0).sum(), sr.groupby(level=0).count()
    loo = [(tot[k] - yi) / (cnt[k] - 1) if cnt[k] > 1 else sr.mean()
           for k, yi in zip(g, y)]
    look = roc_auc_score(y, loo)
    n_eff = cnt.sum() ** 2 / (cnt ** 2).sum()
    print(f"  {label:22s} n={len(y):5d}  n_eff={n_eff:5.1f}  "
          f"randomCV {rand:.3f}  grouped {grp:.3f}  cluster-identity {look:.3f}")

print("\nESM-2 whole-protein embeddings on the T2DM task:")
run(df.reset_index(drop=True), "all entries")
run(df[df.validated].reset_index(drop=True), "ligand-validated")
print("\n(compare ISM: all 0.895/0.603/0.875; validated 0.927/0.453/0.896)")
print(f"peakRSS {rss_gb():.2f} GB")
