#!/usr/bin/env python3
"""
Ligand-site validation of three-tool consensus pockets.

Compares each entry's predicted pocket centroid against the position of the
biologically relevant ligand in the ORIGINAL holo structure, using the two
criteria standard in the pocket-prediction literature:

  DCC = distance from pocket centre to ligand centre of mass
  DCA = distance from pocket centre to the closest ligand heavy atom

A prediction is counted successful at a threshold (default 4 A) if the
criterion is at or below it. Reported for the top-1 pocket (highest
druggability) and for the top-3 and top-5 pockets by druggability, which is
how P2Rank and DeepPocket report their benchmarks.

Usage:
  python3 ligand_validation.py DESCRIPTORS.csv HOLO_DIR [HOLO_DIR2 ...] OUTDIR

Writes: ligand_validation_per_entry.csv, ligand_validation_summary.txt
Reads holo structures only; writes nothing outside OUTDIR.
"""
import sys, os, csv, glob, math, collections

# Non-ligand HETATM codes: solvent, ions, cryoprotectants, buffers, common additives.
EXCLUDE = {
 "HOH","DOD","WAT","H2O",
 "NA","K","LI","CS","RB","CL","BR","IOD","F","MG","CA","ZN","MN","FE","FE2","CU","CU1",
 "NI","CO","CD","HG","AU","AG","PT","PB","BA","SR","CR","MO","W","V","AL","TL","SM","YB",
 "SO4","PO4","NO3","CO3","ACT","ACY","FMT","CIT","TLA","MLA","MLI","OXL","SCN","AZI","CN",
 "GOL","EDO","PEG","PGE","PG4","PG0","1PE","2PE","P6G","XPE","7PE","12P","15P","MPD","BU3",
 "DMS","DMF","IPA","MOH","EOH","ACN","ACE","TRS","EPE","MES","BES","CAC","IMD","BME","DTT",
 "TCE","GSH","BOG","LDA","C8E","OCT","HEX","MYR","PLM","STE","SIN","TAR","SUC","FLC",
 "UNX","UNL","UNK","NH4","NH2","OH","O","PER","PEO",
}
MIN_HEAVY = 6          # a ligand must have at least this many non-hydrogen atoms
THRESHOLDS = (4.0, 5.0)

def parse_hetatm(path):
    """Return {(resname, chain, resseq): [(x,y,z,element), ...]} from HETATM records."""
    lig = collections.defaultdict(list)
    opener = open
    try:
        with opener(path, "r", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("HETATM"):
                    continue
                resn = line[17:20].strip().upper()
                if resn in EXCLUDE:
                    continue
                elem = line[76:78].strip().upper() or line[12:16].strip()[:1].upper()
                if elem == "H" or elem == "D":
                    continue
                try:
                    x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                except ValueError:
                    continue
                alt = line[16]
                if alt not in (" ", "A"):
                    continue
                lig[(resn, line[21], line[22:27].strip())].append((x, y, z))
    except OSError:
        return {}
    return {k: v for k, v in lig.items() if len(v) >= MIN_HEAVY}

def find_holo(pdbid, dirs, cache={}):
    if not cache:
        for d in dirs:
            for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
                if not os.path.isfile(p):
                    continue
                b = os.path.basename(p).lower()
                if not (b.endswith(".pdb") or b.endswith(".ent") or b.endswith(".cif")):
                    continue
                for cand in (b[:-4], b[3:7] if b.startswith("pdb") else None):
                    if cand and len(cand) >= 4:
                        cache.setdefault(cand[:4], p)
    return cache.get(pdbid.lower())

def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    desc, dirs, out = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
    os.makedirs(out, exist_ok=True)

    rows = [r for r in csv.DictReader(open(desc))
            if len(r["protein"]) == 4 and r["protein"].isalnum()]
    by_entry = collections.defaultdict(list)
    for r in rows:
        try:
            by_entry[r["protein"]].append((
                float(r["druggability"]), float(r["volume"] or 0), r["pocket_id"],
                (float(r["center_x"]), float(r["center_y"]), float(r["center_z"]))))
        except (ValueError, KeyError):
            continue
    for k in by_entry:                       # deterministic: druggability, then volume
        by_entry[k].sort(key=lambda t: (-t[0], -t[1], t[2]))

    print(f"entries with usable pockets: {len(by_entry)}")
    print("indexing holo structures ...", flush=True)
    _ = find_holo("0000", dirs)
    print(f"holo files indexed: {len(find_holo.__defaults__[0])}", flush=True)

    per, n_nofile, n_nolig = [], 0, 0
    for i, (pid, pockets) in enumerate(sorted(by_entry.items()), 1):
        if i % 250 == 0:
            print(f"  {i}/{len(by_entry)}", flush=True)
        path = find_holo(pid, dirs)
        if not path:
            n_nofile += 1
            continue
        ligs = parse_hetatm(path)
        if not ligs:
            n_nolig += 1
            per.append(dict(pdb=pid, holo=os.path.basename(path), ligand="",
                            n_ligands=0, dcc="", dca="", rank_best_dca=""))
            continue
        # largest ligand by heavy-atom count is the reference site
        key = max(ligs, key=lambda k: len(ligs[k]))
        atoms = ligs[key]
        cx = sum(a[0] for a in atoms)/len(atoms)
        cy = sum(a[1] for a in atoms)/len(atoms)
        cz = sum(a[2] for a in atoms)/len(atoms)

        def dcc(c): return math.dist(c, (cx, cy, cz))
        def dca(c): return min(math.dist(c, a) for a in atoms)

        best = pockets[0][3]
        dcas = [dca(p[3]) for p in pockets]
        per.append(dict(
            pdb=pid, holo=os.path.basename(path), ligand=key[0], n_ligands=len(ligs),
            dcc=round(dcc(best), 3), dca=round(dca(best), 3),
            rank_best_dca=1 + min(range(len(dcas)), key=lambda j: dcas[j]),
            dca_top3=round(min(dcas[:3]), 3), dca_top5=round(min(dcas[:5]), 3),
            n_pockets=len(pockets)))

    cols = ["pdb","holo","ligand","n_ligands","n_pockets","dcc","dca","dca_top3","dca_top5","rank_best_dca"]
    with open(os.path.join(out, "ligand_validation_per_entry.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in per: w.writerow({c: r.get(c, "") for c in cols})

    ok = [r for r in per if r["dca"] != ""]
    L = [f"Ligand-site validation of three-tool consensus pockets",
         f"  entries with pockets          : {len(by_entry)}",
         f"  holo structure not found      : {n_nofile}",
         f"  no qualifying ligand (>= {MIN_HEAVY} heavy atoms, solvent/ion/buffer excluded): {n_nolig}",
         f"  evaluated                     : {len(ok)}", ""]
    if ok:
        for t in THRESHOLDS:
            for lbl, k in (("top-1", "dca"), ("top-3", "dca_top3"), ("top-5", "dca_top5")):
                n = sum(1 for r in ok if r[k] != "" and r[k] <= t)
                L.append(f"  DCA <= {t:.0f} A, {lbl}: {n:5d}/{len(ok)}  ({n/len(ok)*100:5.1f}%)")
            n = sum(1 for r in ok if r["dcc"] != "" and r["dcc"] <= t)
            L.append(f"  DCC <= {t:.0f} A, top-1: {n:5d}/{len(ok)}  ({n/len(ok)*100:5.1f}%)")
            L.append("")
        ds = sorted(r["dca"] for r in ok)
        q = lambda p: ds[min(len(ds)-1, int(p*len(ds)))]
        L.append(f"  DCA distribution (A): median {q(0.5):.2f}, IQR {q(0.25):.2f}-{q(0.75):.2f}, 90th {q(0.9):.2f}")
    txt = "\n".join(L)
    open(os.path.join(out, "ligand_validation_summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)

if __name__ == "__main__":
    main()
