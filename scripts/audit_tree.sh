#!/usr/bin/env bash
# Read-only audit of ~/PROTEIN_SAR. Writes nothing outside ~/PROTEIN_SAR_v4/outputs.
set -uo pipefail
SRC="$HOME/PROTEIN_SAR"
OUT="$HOME/PROTEIN_SAR_v4/outputs"
mkdir -p "$OUT"
REPORT="$OUT/tree_audit.txt"
exec > >(tee "$REPORT") 2>&1

echo "=============================================="
echo " PROTEIN_SAR read-only audit   $(date -Is)"
echo "=============================================="

echo
echo "### A. INVENTORY"
for pat in spectral_features.csv protein_sequences.fasta pocket_chemistry.csv \
           enriched_pocket_descriptors_3tool.csv P2_entry_to_uniprot.csv \
           clusters_30.csv clusters_50.csv continuous_spearman_cluster_bootstrap.csv \
           per_fold_auc_raw.csv C_margin_sensitivity_grouped_cv.csv; do
  echo "-- $pat"
  find "$SRC" -type f -name "$pat" 2>/dev/null | while read -r f; do
    printf '   %s  %s bytes  %s  md5=%s\n' "$f" "$(stat -c%s "$f")" \
      "$(stat -c%y "$f" | cut -d. -f1)" "$(md5sum "$f" | cut -c1-12)"
  done
done
echo "-- matrix-like files"
find "$SRC" -type f \( -name "*modelling_matrix*" -o -name "*structural_spectral*" -o -name "*matrix*.csv" \) 2>/dev/null \
  | while read -r f; do printf '   %s  %s bytes  md5=%s\n' "$f" "$(stat -c%s "$f")" "$(md5sum "$f"|cut -c1-12)"; done

echo
echo "### E. HOLO STRUCTURES (original, pre-stripping)"
find "$SRC" -type d \( -iname "*raw*" -o -iname "*download*" -o -iname "*pdb*" -o -iname "*struct*" -o -iname "*ent*" \) 2>/dev/null | head -20 | while read -r d; do
  n=$(find "$d" -maxdepth 1 -type f \( -name "*.pdb" -o -name "*.ent" -o -name "*.cif" \) 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] && echo "   $d : $n structure files"
done
echo "   -- HETATM check on 5 samples from the largest such directory:"
BIG=$(find "$SRC" -type f \( -name "*.pdb" -o -name "*.ent" \) 2>/dev/null | xargs -r -n1 dirname | sort | uniq -c | sort -rn | head -1 | awk '{$1="";print substr($0,2)}')
if [ -n "${BIG:-}" ]; then
  echo "      largest dir: $BIG"
  find "$BIG" -maxdepth 1 -type f \( -name "*.pdb" -o -name "*.ent" \) 2>/dev/null | head -5 | while read -r f; do
    printf '      %-45s HETATM lines: %s\n' "$(basename "$f")" "$(grep -c '^HETATM' "$f" 2>/dev/null || echo 0)"
  done
else
  echo "      no .pdb/.ent files found anywhere under $SRC"
fi

echo
echo "### F. PIPELINE SCRIPTS"
find "$SRC" -type f -name "*.py" 2>/dev/null | sort | while read -r f; do
  printf '   %-70s %6s lines\n' "${f#$SRC/}" "$(wc -l < "$f")"
done

echo
echo "### B/C/D. CONTENT CHECKS"
python3 - "$SRC" <<'ENDPY'
import sys, csv, glob, os, collections
src = sys.argv[1]
def pick(name):
    hits = sorted(glob.glob(os.path.join(src, "**", name), recursive=True))
    hits = [h for h in hits if "_prev" not in h] or hits
    return hits[0] if hits else None

def chk(label, got, exp):
    print(f"   {'MATCH   ' if got==exp else 'MISMATCH'} {label}: got {got}, expected {exp}")

f = pick("P2_entry_to_uniprot.csv")
print(f"\n-- P2_entry_to_uniprot.csv  [{f}]")
if f:
    r = list(csv.DictReader(open(f)))
    acc = [(x.get("uniprot_chain_used") or "").strip() for x in r]
    chk("rows", len(r), 2222)
    chk("distinct accessions", len({a for a in acc if a}), 196)
    chk("unmapped", sum(1 for a in acc if not a), 3)

f = pick("clusters_30.csv")
print(f"\n-- clusters_30.csv  [{f}]")
if f:
    r = list(csv.DictReader(open(f)))
    c = collections.Counter(x["cluster"] for x in r)
    chk("entries", len(r), 2222); chk("clusters", len(c), 140)
    chk("largest cluster size", c.most_common(1)[0][1], 462)
    print(f"            largest cluster id = {c.most_common(1)[0][0]} (expected 6rqq)")

f = pick("pocket_chemistry.csv")
print(f"\n-- pocket_chemistry.csv  [{f}]")
if f:
    r = list(csv.DictReader(open(f)))
    chk("rows", len(r), 38864)
    chk("distinct proteins", len({x["protein"] for x in r}), 2308)

f = pick("enriched_pocket_descriptors_3tool.csv")
print(f"\n-- enriched_pocket_descriptors_3tool.csv  [{f}]")
if f:
    r = list(csv.DictReader(open(f)))
    chk("rows", len(r), 6641)
    chk("distinct proteins", len({x["protein"] for x in r}), 2229)
    ts = collections.Counter(x.get("tool_support","") for x in r)
    print(f"            tool_support values: {dict(ts)}")
    bad = [x for x in r if "E+" in x.get("pocket_id","").upper()]
    chk("scientific-notation pocket_ids", len(bad), 19)
    chk("entries affected", len({x['protein'] for x in bad}), 7)

f = pick("spectral_features.csv")
print(f"\n-- spectral_features.csv  [{f}]")
if f:
    r = list(csv.DictReader(open(f)))
    cols = list(r[0].keys()) if r else []
    print(f"   rows: {len(r)}")
    print(f"   columns ({len(cols)}): {cols}")
    cl = pick("clusters_30.csv")
    if cl:
        ids = {x["protein"] for x in csv.DictReader(open(cl))}
        key = cols[0]
        print(f"   join to clusters_30 on '{key}': {sum(1 for x in r if x[key] in ids)} of {len(r)}")
    for c in cols:
        vals = {x[c] for x in r}
        if len(vals) == 1: print(f"   CONSTANT column: {c} = {vals.pop()!r}")
        if all(v.strip()=="" or v.lower()=="nan" for v in vals): print(f"   ALL-NaN column: {c}")
else:
    print("   NOT FOUND")

print("\n-- matrix files")
mats = [p for p in glob.glob(os.path.join(src,"**","*.csv"), recursive=True)
        if any(k in os.path.basename(p).lower() for k in ("matrix","structural_spectral","modelling"))]
if not mats:
    print("   none found; matrix must be rebuilt from descriptors + spectral + length")
for m in mats[:10]:
    with open(m) as fh:
        hdr = fh.readline().strip().split(","); n = sum(1 for _ in fh)
    print(f"   {m}\n      {n} rows x {len(hdr)} cols")
    if len(hdr) <= 40: print(f"      cols: {hdr}")
ENDPY

echo
echo "=============================================="
echo " Report saved to $REPORT"
echo "=============================================="
