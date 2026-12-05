# proteinsar-cbac

Analysis code and data for a study of how disease-target structural datasets are
assembled, and what that assembly does to apparent machine-learning performance.

A set of 2,222 PDB entries retrieved for type 2 diabetes was found to carry the
independent information of roughly twelve units, to contain 51% proteins with no
defensible link to the disease, and to support a cross-validated AUC of 0.93 that is
accounted for almost entirely by protein-family identity.

Held out on an external proteome, the same classifier reaches AUC 0.586
(95% CI 0.561-0.610) — modest, but above chance and above sequence length alone
(0.508). The point of the paper is which internal estimate anticipated that number.
Random-split cross-validation on the validated subset returned 0.927 and overstated
the external value by 0.341 AUC; its interval excluded it. Grouped cross-validation
on 30%-identity clusters returned 0.603 (0.37-0.72) for the spectral features and
0.623 (0.34-0.81) for ESM-2, and both intervals contained it.

The code here implements four controls intended to catch an inflated estimate before
a model is trained: a census of what the retrieval returned, an effective sample size,
ligand-site validation of every detected pocket, and a cluster-identity baseline
evaluated alongside grouped cross-validation.

## Layout

```
scripts/        analysis code (22 scripts)
data/           derived input tables (see Data provenance)
outputs/        computed results quoted in the paper
figures/main/   manuscript figure panels (PNG 600 dpi + SVG)
figures/SI/     supplementary figure panels
```

## Reproducing the numbers

`scripts/reproduce_v4.py` recomputes every headline value and prints PASS or FAIL for
each.

```bash
python3 scripts/reproduce_v4.py data outputs
```

`data` is never written to. Every script takes the same two arguments: an input
directory and a writable output directory. No script contains an absolute path.

Requirements: Python 3.10+, numpy, pandas, scikit-learn, scipy, matplotlib. The
embedding arm additionally needs torch and transformers.

## Run order, from scratch

| Step | Script | Produces |
|---|---|---|
| 1 | `audit_tree.sh` | read-only inventory of the data tree |
| 2 | `curate_targets.py` | curation tiers: core / sensitivity / excluded |
| 3 | `ligand_validation.py` | DCC/DCA validation of each detected pocket |
| 4 | `validated_subset.py` | prediction on the ligand-validated subset |
| 5 | `silhouette.py` | clustering silhouette at entry and protein level |
| 6 | `robust.py`, `cis.py`, `boot.py`, `splitfix.py` | jackknife, permutation, bootstrap, fold independence |
| 7 | `atlas_core.py` | descriptive atlas on the curated core |
| 8 | `esm_t2dm_v2.py` then `esm_intervals.py` | ESM-2 embedding arm and its intervals |
| 9 | `relabel_pdbbind.py` | external labels recomputed under the internal rule |
| 10 | `pdbbind_external.py` | external validation, run on the relabelled table |
| 11 | `biolip_controls_v3.py` | specificity check on a properly powered cohort |
| 12 | `make_main_panels.py`, `make_si_panels.py` | figure panels |

Step 9 must run before step 10. It is explained below.

## The external labels

An earlier version of this analysis scored the external set at AUC 0.512 and
concluded that nothing transferred. That number was an artefact of the label, not a
property of the model.

The internal label counts **residues** in a pocket and classes them as the pipeline in
`pocket_chemistry.py` does — six hydrophobic residues, with cysteine unclassified and
histidine charged. The first external script counted **atoms** over a different residue
set. Two definitions of the same word, so the external evaluation was testing the
classifier against a target it had never been trained on.

`relabel_pdbbind.py` recomputes the external labels under the internal rule, reading
residues from the mol2 `@<TRIPOS>ATOM` block and grouping by `subst_id`. It handles the
protonation and modification variants (HID/HIE/HIP, CYX, MSE). Running it moves the
external AUC along a gradient as the definitions converge:

| External label definition | AUC |
|---|---|
| atom counts, different residue set (as first reported) | 0.512 |
| residue counts, different residue set | 0.545 |
| residue counts, internal residue set (matched) | 0.586 |

Only the last row is a valid test. The first two measure definitional distance.

`pdbbind_external.py` does not compute labels. It reads `true_class` out of the CSV it
is given, so it must be pointed at the relabelled table and not at the original
benchmark file:

```bash
python3 scripts/relabel_pdbbind.py <pdbbind_dir> outputs
python3 scripts/pdbbind_external.py outputs/pdbbind_relabelled.csv outputs
```

`data/pdbbind_benchmark_results_v2.csv` is kept for provenance, but its `true_class`
column is the atom-count label and must not be used for the external evaluation.

The lesson generalises past this dataset: an external validation that reports near-chance
performance should be checked for label drift before it is reported as a negative result.

## Figures

Each panel is a separate file, in PNG at 600 dpi and in SVG. Panel letters are added by
LaTeX in the manuscript and are not drawn into the images, so every file also stands
alone.

```bash
python3 scripts/make_main_panels.py data figures/main
python3 scripts/make_si_panels.py   data figures/SI
```

Both write SVG, PDF and PNG for every panel. `figstyle.py` holds the shared style:
TeX Gyre Pagella at the manuscript's metrics, the Okabe-Ito colourblind-safe palette,
Type 42 embedded fonts.

## Data provenance

`data/` holds derived tables, not raw structures. The 2,222 PDB files are not
redistributed here: they are retrievable from RCSB by the accessions in
`data/P2_entry_to_uniprot.csv`. The external complexes come from PDBbind and are
subject to its own licence; `relabel_pdbbind.py` takes the directory as an argument
rather than bundling the data.

Pocket detection used FPocket v4.0, P2Rank v2.4 and DeepPocket; sequence clustering
used MMseqs2 at 30% identity; embeddings used `facebook/esm2_t12_35M_UR50D`.

## Citation

The manuscript is under progress. Until it appears online, cite this repository by its archived DOI.
