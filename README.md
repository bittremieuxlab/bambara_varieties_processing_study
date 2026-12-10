# Bambara groundnut malting and dehulling: figures and tables

Rebuilds the processed data from the MZmine, GNPS2 and SIRIUS exports and writes every figure
(1–5, S1–S7) and supplementary table (S1, S2) of the manuscript.

## Run

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python ./run_all.sh
```

Takes about two minutes. Figures go to `output/figures/` (PDF, SVG, PNG), tables to `output/tables/`;
the intermediate projects are built in `projects/`.

Figures use Arial. Where it is not installed, matplotlib falls back to Liberation Sans or DejaVu Sans,
which changes text metrics but not the data.

## Results

`results/` holds the manuscript's supplementary tables as published (identical to what `run_all.sh` writes to
`output/tables/`):

| File | Content |
|---|---|
| `Table_S1_volcano_counts.csv` | significant features up / down per contrast, and shared across varieties vs variety-specific (Figure 1c) |
| `Table_S2_features.csv` | every analysed feature (3,123): annotation, grouping, abundance and statistics |
| `Table_S2_features_columns.csv` | column definitions for Table S2 |

## Data

`data/bambara_data_noC3/`: 24 samples (3 varieties × control / malted / dehulled, cream/dehulled excluded, 3 replicates)

| File | Source |
|---|---|
| `*_full_feature_table.csv`, `*_networks_iimn.graphml`, `*_iimn_fbmn.mgf` | MZmine export (`*_batch.mzbatch`) |
| `metadata.csv` | sample groups and dry weights |
| `contrasts.yaml`, `contrasts_malted_vs_dehulled.yaml` | the ten pairwise Welch t-tests |
| `merged_results_with_gnps.tsv` | GNPS2 library search, task 5f7b5204347f4586af4c971e8eecd357 |
| `merged_results_with_gnps_suspects.tsv`, `*-filtered_pairs.tsv` | GNPS2 FBMN with suspect library, task 7b1eb5f6cf16472482e98c2c762d7416 |
| `structure_identifications_top-4.tsv`, `canopus_formula_summary-4.tsv` | SIRIUS 6.3.12, CSI:FingerID and CANOPUS |
| `np_classifier_cache.parquet` | NPClassifier results for the SIRIUS structures, so no web query is needed |
| `viz.yaml` | colours and markers |

`data/bambara_data_noC3_QC/`: the same 24 samples plus the QC injection (Figure S1b).
`data/bambara_data_wC3/`: all 27 samples, cream/dehulled included (Figure S1a).

`data/external/`: results of web or separate-environment searches, used as they are:
`mummichog_pathways.tsv` (mummichog 2.7 against KEGG models, Figure 5a), `masst_matches.tsv` and
`plant_masst_lineages.csv` (fastMASST, microbeMASST and plantMASST, Figure 5c), and
`masst_all_matches_redu.tsv` (every fastMASST match of the Figure 5c features with its pan-ReDU, GFOP and
MassIVE dataset metadata, Figures 5c, S6 and S7), and
`biotransformer_omest_products.tsv` (BioTransformer predictions from O-methylsterigmatocystin, Figure S7b).

Raw mzML files: MassIVE [MSV000104078](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000104078).

## Code

Processing uses [metabproject](https://github.com/AlejandroMC28/metabproject) v0.2.1.
`scripts/build_projects.py` builds the projects; `feature_relations.py`, `feature_groups.py` and
`node_table.py` add isotope, adduct and in-source fragment links, MZmine correlation groups and a
per-feature table; the remaining scripts write one figure or table each.

## License

Code: Apache License 2.0 (`LICENSE`).
