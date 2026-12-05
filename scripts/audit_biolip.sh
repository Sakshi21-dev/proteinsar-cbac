#!/usr/bin/env bash
# Read-only inventory of the BioLiP / ESM-2 side of the tree.
set -uo pipefail
SRC="$HOME/PROTEIN_SAR"; OUT="$HOME/PROTEIN_SAR_v4/outputs"; mkdir -p "$OUT"
exec > >(tee "$OUT/biolip_audit.txt") 2>&1
echo "=== BioLiP / ESM-2 inventory  $(date -Is)"

echo; echo "### A. Candidate cohort / matrix files"
find "$SRC" -type f \( -iname "*structural_modelling_matrix*" -o -iname "*biolip*" \
  -o -iname "*dedup*dataset*" -o -iname "*cohort*" \) \
  \( -name "*.csv" -o -name "*.tsv" -o -name "*.parquet" \) 2>/dev/null \
  | while read -r f; do printf '   %-85s %10s B\n' "${f#$SRC/}" "$(stat -c%s "$f")"; done | head -40

echo; echo "### B. ESM embedding arrays (.npy / .npz / .pt)"
find "$SRC" -type f \( -name "*.npy" -o -name "*.npz" -o -name "*.pt" \) 2>/dev/null \
  | while read -r f; do printf '   %-85s %10s B\n' "${f#$SRC/}" "$(stat -c%s "$f")"; done | head -30

echo; echo "### C. Cluster / grouping files on that side"
find "$SRC" -type f -iname "*clust*" \( -name "*.csv" -o -name "*.tsv" \) 2>/dev/null \
  | while read -r f; do printf '   %-85s %10s B  rows=%s\n' "${f#$SRC/}" "$(stat -c%s "$f")" "$(( $(wc -l < "$f") - 1 ))"; done | head -30

echo; echo "### D. Fold assignments and model results"
find "$SRC" -type f \( -iname "*fold*" -o -iname "*model_full*" -o -iname "*mae*" \
  -o -iname "*composition_sensitivity*" \) -name "*.csv" 2>/dev/null \
  | while read -r f; do printf '   %-85s %10s B\n' "${f#$SRC/}" "$(stat -c%s "$f")"; done | head -30

echo; echo "### E. Headers of the most promising matrices"
for f in $(find "$SRC" -type f -iname "*structural_modelling_matrix*" -name "*.csv" 2>/dev/null | head -3); do
  echo "-- ${f#$SRC/}"
  echo "   rows: $(( $(wc -l < "$f") - 1 ))"
  head -1 "$f" | tr ',' '\n' | head -45 | nl | sed 's/^/     /'
  echo "     ... ($(head -1 "$f" | tr ',' '\n' | wc -l) columns total)"
done

echo; echo "### F. v3.1 output directories"
find "$SRC/structural_validation" -maxdepth 1 -type d 2>/dev/null | sed "s|$SRC/||" | sort | head -40
