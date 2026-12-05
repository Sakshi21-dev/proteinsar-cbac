#!/usr/bin/env python3
"""
External validation arm: the T2DM-trained pharmacophore predictor applied to 2,000
non-T2DM PDBbind complexes.

This is NOT the four-control protocol -- it does not need to be. The four controls exist
to approximate what an external test would tell you when you cannot run one. Here an
external test was actually run, so it supersedes them: different proteins, no shared
training data, no split to argue about.

Computes: AUC with a bootstrap interval, the majority-class baseline the accuracy must be
read against, per-class performance, and two confound checks -- whether sequence length
alone predicts the label, and whether the model's output is a function of length.

Usage: python3 pdbbind_external.py PATH_TO_pdbbind_benchmark_results_v2.csv OUT
"""
import sys, os, json, numpy as np, pandas as pd
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, brier_score_loss)
from scipy.stats import spearmanr

src, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(src)
y, p, yh = d.true_class.values, d.pred_prob.values, d.pred_class.values
L = d.seq_length.values
n = len(y)

print(f"n = {n} complexes, {d.pdb_id.nunique()} unique PDB ids")
print(f"class balance: {y.mean():.1%} positive ({int(y.sum())} vs {int((1-y).sum())})")

auc = roc_auc_score(y, p)
rng = np.random.default_rng(7)
bs = [roc_auc_score(y[i], p[i]) for i in
      (rng.integers(0, n, n) for _ in range(5000))
      if True]
bs = np.array([b for b in bs if not np.isnan(b)])
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f"\nexternal AUC = {auc:.4f}   95% bootstrap {lo:.3f}-{hi:.3f}")
print(f"   contains 0.5: {lo <= 0.5 <= hi}")

maj = max(y.mean(), 1 - y.mean())
acc = accuracy_score(y, yh)
print(f"\naccuracy {acc:.4f}   majority-class baseline {maj:.4f}   "
      f"difference {acc-maj:+.4f}")
print(f"balanced accuracy {balanced_accuracy_score(y, yh):.4f}  (chance 0.5)")
tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
print(f"confusion: TN {tn}  FP {fp}  FN {fn}  TP {tp}")
print(f"Brier score {brier_score_loss(y, p):.4f}  "
      f"(predicting the base rate everywhere: {np.mean((y-y.mean())**2):.4f})")

# confound checks
auc_len = roc_auc_score(y, L)
auc_len = max(auc_len, 1 - auc_len)
rho, pv = spearmanr(p, L)
print(f"\nconfound checks")
print(f"  sequence length alone as a classifier: AUC {auc_len:.4f}")
print(f"  Spearman(pred_prob, seq_length) = {rho:+.4f}  p = {pv:.2g}")
print(f"  -> {'length explains more than the model does' if auc_len > auc else 'model is not merely reading length'}")

# spread of the predictor: a model outputting near-constant probabilities is not deciding
print(f"\npred_prob: min {p.min():.3f}  median {np.median(p):.3f}  max {p.max():.3f}  "
      f"SD {p.std():.3f}")
print(f"  share within 0.05 of the median: {np.mean(np.abs(p-np.median(p))<0.05):.1%}")

json.dump({"n": int(n), "unique_ids": int(d.pdb_id.nunique()),
           "positive_rate": float(y.mean()), "auc": float(auc),
           "auc_lo": float(lo), "auc_hi": float(hi),
           "contains_half": bool(lo <= 0.5 <= hi),
           "accuracy": float(acc), "majority_baseline": float(maj),
           "balanced_accuracy": float(balanced_accuracy_score(y, yh)),
           "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
           "brier": float(brier_score_loss(y, p)),
           "auc_seq_length_alone": float(auc_len),
           "spearman_prob_length": float(rho),
           "pred_prob_sd": float(p.std())},
          open(os.path.join(OUT, "pdbbind_external.json"), "w"), indent=1)
print(f"\n-> {os.path.join(OUT,'pdbbind_external.json')}")
