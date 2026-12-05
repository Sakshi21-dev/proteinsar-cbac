# ProteinSAR — CBAC submission package (v4)

Manuscript: `ProteinSAR_CBAC.tex` (elsarticle, 15 pp, 27 refs)
Figures:    `figs/` — main figures as .pdf (vector) + .png (preview)
Tables:     `tables/` — supplementary tables S1–S7, S9
Scripts:    `scripts/` — everything needed to regenerate every headline number

## Build

```bash
latexmk -pdf ProteinSAR_CBAC.tex
```

## Reproduce the numbers

`scripts/reproduce_v4.py` checks all 20 headline values in the manuscript against a
freshly computed run and prints PASS/FAIL per value. It passes 20/20 on both machines
used during preparation.

```bash
python3 scripts/reproduce_v4.py <SRC> <OUT>
```

`SRC` = the original data tree (read-only). `OUT` = a writable directory for outputs.
No script writes to `SRC`.

## Run order, if regenerating from scratch

| Step | Script | Produces |
|---|---|---|
| 1 | `audit_tree.sh` | read-only inventory of the data tree |
| 2 | `curate_targets.py` | `curation_tiers.csv` — core / sensitivity / excluded |
| 3 | `ligand_validation.py` | `ligand_validation_per_entry.csv` — DCC/DCA per entry |
| 4 | `validated_subset.py` | the validated-subset prediction arm |
| 5 | `silhouette.py` | entry-level vs protein-level silhouette |
| 6 | `robust.py`, `cis.py`, `boot.py`, `splitfix.py` | jackknife, permutation, bootstrap, fold independence |
| 7 | `atlas_core.py` | descriptive atlas on the core arm |
| 8 | `esm_t2dm_v2.py` | ESM-2 embedding arm (see note) |
| 8b | `esm_intervals.py` | resampling intervals for the embedding arm |
| 9 | `pdbbind_external.py` | external validation arm (Section 3.6) |
| 10 | `biolip_controls_v3.py` | BioLiP specificity check |
| 11 | `fig_*.py` + `style.py` | main figures |

## Notes

**`esm_t2dm_v2.py`** processes one sequence per forward pass and checkpoints every
100 sequences, so an interrupted run resumes rather than restarting. Resuming
reproduces a bit-identical result to an uninterrupted run. An earlier batched version
was removed: it allocated O(L^2) attention over padding and was killed by the OOM
killer on a 16 GB laptop.

Loading `facebook/esm2_t12_35M_UR50D` through `AutoModel` emits a
`newly initialized` warning for the masked-LM and contact heads. Those heads are not
used — only `last_hidden_state` from the pretrained encoder is pooled — so no
untrained parameters contribute to the embeddings.

**`biolip_controls_v3.py`** supersedes two earlier versions, which have been removed:
v1 mis-resolved the grouping column and collapsed to a single group; v2 summed
directional pair columns and double-counted every contact. v3 uses the dedicated
`heteroatom_proximity_pairs_le_3p5A` endpoint and groups on `cluster_rep` at 30%
identity.

**Figure fonts** are TeX Gyre Pagella (metric-compatible with Palatino Linotype),
embedded as Type 42, 600 dpi. Colours are the Okabe–Ito colourblind-safe palette.

## Documents

- `ProteinSAR_CBAC.tex` -- main text (build on Overleaf; needs `elsarticle`)
- `ProteinSAR_CBAC_SI.tex` -- Supplementary Information, builds anywhere with
  `article` + `longtable`; falls back from TeX Gyre Pagella to `mathpazo` if the
  former is absent. Compiled PDF included.

## Still outstanding before submission

- Zenodo deposit; DOI to replace the `% CITE: Zenodo DOI` marker in the .tex
- Main-text PDF to be built on Overleaf
