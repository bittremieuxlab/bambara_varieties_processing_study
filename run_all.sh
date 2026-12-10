#!/usr/bin/env bash
# Rebuild the projects from data/ and write every figure and table to output/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
D=data/bambara_data_noC3
P=projects/bambara_project_noC3
mkdir -p output/figures output/tables

$PY scripts/build_projects.py
$PY scripts/feature_relations.py $D $P
$PY scripts/feature_groups.py $D $P/analysis/feature_groups.tsv $P/analysis/feature_relations.tsv \
    $P/annotations/merged.parquet $P/features/feature_table.parquet
$PY scripts/node_table.py

$PY scripts/tableS2_annotations.py
$PY scripts/figure4_aglycone_patterns.py
$PY scripts/figure4_prenyl_products.py
$PY scripts/figure4_family_summary.py
$PY scripts/tableS2_features.py

$PY scripts/fig1_overview.py
$PY scripts/fig2_chemical_classes.py --stacked
$PY scripts/fig3_malt_vs_dehull.py
$PY scripts/fig4_network.py
$PY scripts/fig5_fungal_signals.py
for s in figS1_qc_exclusion figS2_specificity figS3_npc_classes figS4_network_clustering figS5_flavonoid_conjugates \
         figS6_masst_occurrences figS7_omest_series; do
    $PY scripts/$s.py
done
