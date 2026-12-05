#!/usr/bin/env python3
"""
Stage 1 of the two-arm rerun: classify the mapped UniProt accessions of the
retrieved set into a defensible T2DM core, a sensitivity tier, and excluded.

Reads  : P2_entry_to_uniprot.csv   (pdb, uniprot_chain_used, uniprot_name_chain_used)
Writes : curation_tiers.csv        (accession, name, entries, tier, rationale)
         arm_core_entries.txt      (PDB ids of the curated core arm)
         arm_retrieved_entries.txt (PDB ids of the full retrieved arm)
         curation_summary.txt

Tiers
  core        Established T2DM / insulin-resistance / diabetic-complication target
              with a recognised mechanistic or therapeutic link.
  sensitivity Defensible metabolic link but indirect, or contributes heavy
              redundancy; reported as a sensitivity arm, not in the core.
  excluded    No defensible T2DM link (oncology, infection, coagulation,
              neurodegeneration, non-human, or promiscuous screening target).

Edit CORE / SENSITIVITY below after author review. Rationales must be
author-verifiable: each is a claim about that protein, not about the pipeline.
"""
import csv, sys, collections, pathlib

IN = sys.argv[1] if len(sys.argv) > 1 else "P2_entry_to_uniprot.csv"
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(".")

# --- Tier definitions, keyed on the UniProt entry-name stem (without _HUMAN) ---
# Set STRICT=True to restrict the core arm to targets with an approved drug or a
# canonical insulin-signalling role (the 320-entry set). STRICT=False keeps the
# broader 34-protein core. Proteins demoted under STRICT move to sensitivity.
STRICT = True
STRICT_KEEP = {"FABP4","FABPH","FABP5","FABPL","ALDR","PTN1","PPARG","PPARA",
               "INS","MCR","PDPK1","AKT1","AKT3","AAKG1"}

CORE = {
    "FABP4":  "Adipocyte fatty-acid binding protein; lipid chaperone, inhibitors improve insulin sensitivity in rodent models",
    "FABPH":  "Heart/muscle FABP (FABP3); fatty-acid handling in insulin-responsive tissue",
    "FABP5":  "Epidermal FABP; compensatory lipid chaperone with FABP4 in metabolic phenotypes",
    "FABPL":  "Liver FABP (FABP1); hepatic fatty-acid transport",
    "ALDR":   "Aldose reductase (AKR1B1); polyol pathway, established diabetic-complication target",
    "AK1BA":  "AKR1B10; aldo-keto reductase family, polyol pathway adjacent",
    "AK1C3":  "AKR1C3; prostaglandin F synthase with adipogenic and insulin-sensitivity roles",
    "PTN1":   "PTP1B; negative regulator of insulin receptor signalling, canonical T2DM target",
    "PTN11":  "SHP2; insulin and leptin signalling phosphatase",
    "PTN6":   "SHP1; insulin receptor signalling phosphatase",
    "PPARG":  "PPAR-gamma; receptor for thiazolidinediones, approved T2DM drug class",
    "PPARA":  "PPAR-alpha; fibrate receptor, lipid and glucose homeostasis",
    "INS":    "Insulin; the hormone itself, and analogue design target",
    "PDPK1":  "PDK1; node of the PI3K-AKT insulin signalling cascade",
    "AKT1":   "AKT1; central insulin signalling kinase",
    "AKT3":   "AKT3; insulin signalling kinase paralogue",
    "JAK2":   "JAK2; leptin and inflammatory signalling linked to insulin resistance",
    "JAK1":   "JAK1; inflammatory signalling in insulin resistance",
    "NAMPT":  "NAMPT; NAD salvage, insulin secretion and sensitivity",
    "SIR2":   "SIRT2; NAD-dependent deacetylase in metabolic regulation",
    "SIR3":   "SIRT3; mitochondrial deacetylase in metabolic regulation",
    "AAKG1":  "AMPK gamma-1 subunit; metformin-associated energy sensor",
    "MGLL":   "Monoacylglycerol lipase; endocannabinoid and lipolytic control",
    "NOTUM":  "NOTUM; Wnt-pathway carboxylesterase with adipogenesis and glucose-metabolism links",
    "VDR":    "Vitamin D receptor; epidemiological and mechanistic links to insulin secretion",
    "MCR":    "Mineralocorticoid receptor; metabolic syndrome component",
    "RORG":   "ROR-gamma; metabolic and inflammatory transcription factor",
    "C11B1":  "CYP11B1; steroidogenesis, cortisol-driven insulin resistance",
    "KPYM":   "Pyruvate kinase M2; glycolytic flux",
    "GSHR":   "Glutathione reductase; oxidative stress in diabetic complications",
    "IL1B":   "IL-1 beta; islet inflammation, anakinra trials in T2DM",
    "TNFA":   "TNF-alpha; canonical mediator of obesity-induced insulin resistance",
    "EGLN1":  "PHD2; hypoxia signalling in adipose tissue and insulin sensitivity",
}

SENSITIVITY = {
    "BRD4":   "Bromodomain; adipogenesis and metabolic-inflammation literature, but 175 entries add heavy redundancy",
    "BRD1":   "Bromodomain family member; indirect metabolic link",
    "BRD2":   "BRD2; reported links to insulin secretion and adiposity",
    "BRD3":   "Bromodomain family member; indirect metabolic link",
    "BRPF1":  "Bromodomain/PHD finger; indirect",
    "CBP":    "CREBBP; metabolic gene transcription, highly pleiotropic",
    "KDM4D":  "Histone demethylase; epigenetic metabolic regulation claimed but weak, 194 entries",
    "KDM5A":  "Histone demethylase; epigenetic metabolic regulation, weak",
    "KDM1A":  "LSD1; adipocyte differentiation, weak",
    "HDAC2":  "HDAC2; metabolic gene regulation, pleiotropic",
    "HDAC6":  "HDAC6; metabolic and inflammatory, pleiotropic",
    "HDAC8":  "HDAC8; pleiotropic",
    "SETD7":  "SETD7; reported insulin-gene regulation, weak",
    "KMT5A":  "KMT5A; indirect",
    "MIF":    "MIF; inflammatory cytokine associated with insulin resistance",
    "IL8":    "IL-8; inflammatory marker in metabolic disease",
    "CAH12":  "Carbonic anhydrase XII; CA-family metabolic links are contested",
    "CAH1":   "Carbonic anhydrase I; CA-family metabolic links are contested",
    "CAH13":  "Carbonic anhydrase XIII; contested",
    "CAH7":   "Carbonic anhydrase VII; contested",
    "CAH9":   "Carbonic anhydrase IX; contested",
    "PDE4D":  "PDE4D; cAMP signalling, roflumilast improved glycaemia in trials",
    "PDE5A":  "PDE5A; endothelial function in diabetes",
    "PDE2A":  "PDE2A; cAMP/cGMP signalling",
    "PDE10":  "PDE10A; indirect",
    "FKB1A":  "FKBP1A; mTOR-complex associated",
    "FKBP5":  "FKBP5; glucocorticoid signalling and metabolic phenotype",
    "HYES":   "Soluble epoxide hydrolase; insulin sensitivity in rodent models",
    "LKHA4":  "LTA4 hydrolase; inflammatory lipid mediator",
    "HPGDS":  "Prostaglandin D synthase; adipose inflammation",
    "PTGES":  "Prostaglandin E synthase; adipose inflammation",
    "ESR1":   "Estrogen receptor alpha; metabolic effects, pleiotropic",
    "ANDR":   "Androgen receptor; metabolic effects, pleiotropic",
    "PRGR":   "Progesterone receptor; pleiotropic",
    "RARG":   "RAR-gamma; adipogenesis, indirect",
    "TNKS1":  "Tankyrase 1; Wnt/PARP, GLUT4 trafficking reported",
    "TNKS2":  "Tankyrase 2; as above",
    "MK01":   "ERK2; downstream of insulin receptor, highly pleiotropic",
    "MK03":   "ERK1; as above",
    "MK08":   "JNK1; obesity-induced insulin resistance, pleiotropic",
    "MK14":   "p38-alpha; stress signalling, pleiotropic",
    "PPAC":   "Low-molecular-weight PTP; insulin receptor dephosphorylation reported",
    "NQO2":   "NQO2; oxidative stress, indirect",
    "GSTP1":  "GSTP1; oxidative stress, indirect",
    "ALDH2":  "ALDH2; aldehyde detoxification, diabetic complication links",
    "AL3A1":  "ALDH3A1; as above",
    "PYR1":   "CAD/dihydroorotase domain; metabolic but not T2DM-specific",
}

rows = list(csv.DictReader(open(IN)))
cnt, nm = collections.Counter(), {}
for r in rows:
    a = (r.get("uniprot_chain_used") or "").strip() or "UNMAPPED"
    cnt[a] += 1
    n = (r.get("uniprot_name_chain_used") or "").strip()
    if a not in nm and n:
        nm[a] = n

def stem(name):
    return name.split("_")[0] if name else ""

def tier_of(name):
    s = stem(name)
    if name and "_" in name and not name.endswith("_HUMAN"):
        return "excluded", "Mapped chain is not human"
    if ";" in (name or ""):
        return "excluded", "Entry maps to multiple chains/organisms; ambiguous assignment"
    if s in CORE:
        if STRICT and s not in STRICT_KEEP:
            return "sensitivity", CORE[s] + " [demoted under STRICT: no approved T2DM drug and not a canonical insulin-pathway node]"
        return "core", CORE[s]
    if s in SENSITIVITY:
        return "sensitivity", SENSITIVITY[s]
    return "excluded", "No defensible T2DM mechanistic or therapeutic link identified"

recs = []
for acc, n in cnt.most_common():
    name = nm.get(acc, "UNMAPPED")
    t, why = ("excluded", "No UniProt mapping") if acc == "UNMAPPED" else tier_of(name)
    recs.append((acc, name, n, t, why))

with open(OUT / "curation_tiers.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["accession", "uniprot_name", "entries", "tier", "rationale"])
    w.writerows(recs)

tierset = {t: {a for a, _, _, tt, _ in recs if tt == t} for t in ("core", "sensitivity", "excluded")}
def ids(tiers):
    return [r["pdb"] for r in rows
            if ((r.get("uniprot_chain_used") or "").strip() or "UNMAPPED") in set().union(*[tierset[t] for t in tiers])]

core_ids = ids(["core"])
(OUT / "arm_core_entries.txt").write_text("\n".join(sorted(set(core_ids))) + "\n")
(OUT / "arm_core_plus_sens_entries.txt").write_text("\n".join(sorted(set(ids(["core", "sensitivity"])))) + "\n")
(OUT / "arm_retrieved_entries.txt").write_text("\n".join(sorted({r["pdb"] for r in rows})) + "\n")

lines = []
for t in ("core", "sensitivity", "excluded"):
    e = sum(n for _, _, n, tt, _ in recs if tt == t)
    p = len(tierset[t])
    lines.append(f"{t:12s} {p:4d} accessions  {e:5d} entries  ({e/len(rows)*100:5.1f}%)")
lines.append("")
lines.append("Core arm, largest contributors:")
for acc, name, n, t, _ in recs:
    if t == "core":
        lines.append(f"   {stem(name) or acc:10s} {n:5d}")
txt = "\n".join(lines)
(OUT / "curation_summary.txt").write_text(txt + "\n")
print(txt)
