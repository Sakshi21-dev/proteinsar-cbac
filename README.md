# proteinsar-cbac

Analysis code and data for a study of how disease-target structural datasets are
assembled, and what that assembly does to apparent machine-learning performance.

A set of 2,222 PDB entries retrieved for type 2 diabetes was found to carry the
independent information of roughly twelve units, to contain 51% proteins with no
defensible link to the disease, and to support a cross-validated AUC of 0.93 that is
accounted for almost entirely by protein-family identity. A classifier trained on it
reaches AUC 0.512 on an external proteome — below what sequence length alone achieves.

The code here implements four controls intended to catch that situation before a model
is trained: a census of what the retrieval returned, an effective sample size, ligand-site
validation of every detected pocket, and a cluster-identity baseline evaluated alongside
grouped cross-validation.

## Layout

```
scripts/    analysis code
data/       derived input tables (see Data provenance)
outputs/    computed results quoted in the paper
figs/       figures produced by scripts/fig_*.py
```

## Reproducing the numbers

`scripts/reproduce_v4.py` recomputes every headline value and prints PASS or FAIL for
each. It reports 20/20 PASS on the machines used to prepare this work.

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
| 9 | `pdbbind_external.py` | external validation on non-T2DM complexes |
| 10 | `biolip_controls_v3.py` | specificity check on a properly powered cohort |
| 11 | `fig_*.py` with `style.py` | figures |

## Data provenance

`data/` holds derived tables, not raw structures. The 2,222 PDB files are not
redistributed here: they are retrievable from RCSB by the accessions in
`data/P2_entry_to_uniprot.csv`. Everything needed to rerun the analysis without
re-downloading structures is present.

`data/pdbbind_benchmark_results_v2.csv` holds per-complex predictions for the external
validation arm; the underlying PDBbind structures are not redistributed.

## Notes

`esm_t2dm_v2.py` processes one sequence per forward pass and checkpoints every 25
sequences, so an interrupted run resumes rather than restarting. A resumed run
reproduces a bit-identical result. Loading `esm2_t12_35M_UR50D` through `AutoModel`
warns that the masked-LM and contact heads were newly initialised; those heads are not
used, only `last_hidden_state` from the pretrained encoder is pooled.

`biolip_controls_v3.py` supersedes two earlier versions not included here: the first
mis-resolved the grouping column, the second double-counted directional contact pairs.

## Citation

A manuscript describing this work is under process. Citation details will be added here
on acceptance.
