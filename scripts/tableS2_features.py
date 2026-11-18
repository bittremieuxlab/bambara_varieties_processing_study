"""Table S2: every analysed feature, with annotation, grouping, abundance and statistics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
TABLES = ROOT / "output" / "tables"
GROUPS = ["red_control", "red_dehulled", "red_malted", "cream_control", "cream_malted",
          "brown_control", "brown_dehulled", "brown_malted"]
CONTRASTS = ["red_dehulled_vs_control", "red_malted_vs_control", "cream_malted_vs_control",
             "brown_dehulled_vs_control", "brown_malted_vs_control", "control_red_vs_cream",
             "control_red_vs_brown", "control_cream_vs_brown", "red_malted_vs_dehulled", "brown_malted_vs_dehulled"]

X = pd.read_parquet(P / "features" / "feature_table.parquet")
ids = X.index
meta = pd.read_parquet(P / "features" / "metadata.parquet")
det = pd.read_parquet(P / "features" / "detection_mask.parquet").reindex(ids)
ms1 = pd.read_parquet(P / "features" / "ms1_features.parquet").reindex(ids)
ann = pd.read_parquet(P / "annotations" / "merged.parquet").reindex(ids)
sir = pd.read_parquet(P / "annotations" / "sirius.parquet").reindex(ids)
gnps = pd.read_parquet(P / "annotations" / "gnps.parquet").reindex(ids)
grp = pd.read_csv(P / "analysis" / "feature_groups.tsv", sep="\t").set_index("feature_id").reindex(ids)
rel = pd.read_csv(P / "analysis" / "feature_relations.tsv", sep="\t").set_index("feature_id").reindex(ids)
net = pd.read_parquet(P / "network" / "nodes.parquet").reindex(ids)
fam = pd.read_csv(TABLES / "figure4_family_summary.csv").set_index("component_id")["family"]
cur = pd.read_csv(TABLES / "tableS2_compound_annotations.csv").set_index("feature_id")

msi = pd.Series(np.where(ann.confidence.notna(), "2", np.where(ann.annotation_source.notna(), "3", "")), index=ids)
msi.update(cur.msi_level.astype(str))

T = pd.DataFrame({
    "feature_id": ids,
    "mz": ms1.mz.round(4).to_numpy(),
    "rt_min": ms1.rt.round(3).to_numpy(),
    "max_height": ms1.height.round(0).astype("Int64").to_numpy(),
    "has_ms2": (ms1.fragment_scans > 0).to_numpy(),
    "correlation_group": grp.group_id.astype("Int64").to_numpy(),
    "ion_role": grp.role.to_numpy(),
    "representative": grp.representative.astype(bool).to_numpy(),
    "parent_feature": rel.parent.astype("Int64").to_numpy(),
    "relation_to_parent": rel.relation.str.replace(r"^-", "loss of ", regex=True).to_numpy(),
    "in_source_fragment": rel.isf_confident.fillna(False).astype(bool).to_numpy(),
    "molecular_family": net.component_id.astype("Int64").to_numpy(),
    "molecular_family_size": net.n_component_members.astype("Int64").to_numpy(),
    "molecular_family_name": net.component_id.map(fam).to_numpy(),
    "msi_level": msi.to_numpy(),
    "name": ann.compound_name.to_numpy(),
    "name_curated": cur.compound.reindex(ids).to_numpy(),
    "annotation_source": ann.annotation_source.to_numpy(),
    "gnps_name": gnps.gnps_compound_name.to_numpy(),
    "gnps_mqscore": gnps.gnps_MQScore.round(3).to_numpy(),
    "sirius_name": sir.sirius_compound_name.to_numpy(),
    "sirius_confidence": sir.sirius_confidence.round(3).to_numpy(),
    "sirius_high_confidence": sir.sirius_high_confidence.to_numpy(),
    "formula": ann.mol_formula.to_numpy(),
    "adduct": ann.adduct.to_numpy(),
    "smiles": ann.smiles.to_numpy(),
    "inchikey_2d": ann.inchikey2d.to_numpy(),
    "npc_pathway": ann.npc_pathway.to_numpy(),
    "npc_superclass": ann.npc_superclass.to_numpy(),
    "npc_class": ann.npc_class.to_numpy(),
    "figures": cur.figures.reindex(ids).to_numpy(),
    "ms2_ions": cur.ms2_ions.reindex(ids).to_numpy(),
    "note": cur.caveat.reindex(ids).to_numpy(),
})
means = X.T.groupby(meta.group).mean().T
for g in GROUPS:
    T[f"n_detected_{g}"] = det[meta.index[meta.group == g]].sum(axis=1).to_numpy()
for g in GROUPS:
    T[f"mean_log2_{g}"] = means[g].round(3).to_numpy()
for c in CONTRASTS:
    s = pd.read_parquet(P / "stats" / f"{c}.parquet").reindex(ids)
    a = means.columns[np.isclose(means.sub(s.mean_a, axis=0).abs().max(), 0, atol=1e-6)]
    b = means.columns[np.isclose(means.sub(s.mean_b, axis=0).abs().max(), 0, atol=1e-6)]
    assert len(a) == 1 and len(b) == 1, c
    assert np.allclose(s.log2fc, s.mean_b - s.mean_a), c
    T[f"log2fc_{b[0]}_over_{a[0]}"] = s.log2fc.round(3).to_numpy()
    T[f"q_{b[0]}_vs_{a[0]}"] = s.p_adj.to_numpy()

KEY = {
    "feature_id": "MZmine feature ID (as in the figures and text)",
    "mz": "Precursor m/z (MZmine, averaged over samples); runs about -3.9 ppm low (Methods)",
    "rt_min": "Retention time, min",
    "max_height": "Highest peak height in any sample (MZmine)",
    "has_ms2": "An MS2 spectrum was paired to the feature",
    "correlation_group": "MZmine metaCorrelate group (co-eluting, intensity-correlated features)",
    "ion_role": "Ion identity within the group: iin:<adduct>, grouped or singleton",
    "representative": "Kept as the one feature per compound for class-level counts (Methods 2.6)",
    "parent_feature": "Feature this one is an isotope, adduct or neutral loss of, if any",
    "relation_to_parent": "The isotope, adduct or neutral loss linking it to parent_feature",
    "in_source_fragment": "Confident in-source fragment of parent_feature (Methods 2.6)",
    "molecular_family": "GNPS2 FBMN connected component (blank if not in the network)",
    "molecular_family_size": "Number of features in that component",
    "molecular_family_name": "Family name used in Figure 4, where named",
    "msi_level": "Metabolomics Standards Initiative level: 2, GNPS library match or SIRIUS confidence ≥ 0.64; 3, other in silico structure or class only; blank, no annotation",
    "name": "Merged annotation (priority GNPS library > SIRIUS structure > CANOPUS class)",
    "name_curated": "Name used in the figures and text after manual MS2 review",
    "annotation_source": "Tools contributing to the merged annotation",
    "gnps_name": "GNPS2 library match",
    "gnps_mqscore": "GNPS2 library cosine (MQScore)",
    "sirius_name": "SIRIUS CSI:FingerID top structure",
    "sirius_confidence": "SIRIUS COSMIC confidence score",
    "sirius_high_confidence": "SIRIUS confidence ≥ 0.64",
    "formula": "Molecular formula of the merged annotation",
    "adduct": "Adduct of the merged annotation",
    "smiles": "SMILES of the merged annotation",
    "inchikey_2d": "First block of the InChIKey of the merged annotation",
    "npc_pathway": "NPClassifier pathway (CANOPUS, probability ≥ 0.7)",
    "npc_superclass": "NPClassifier superclass (CANOPUS, probability ≥ 0.7)",
    "npc_class": "NPClassifier class (CANOPUS, probability ≥ 0.7)",
    "figures": "Figure panels in which the compound is named",
    "ms2_ions": "Diagnostic MS2 ions checked in the manual review (m/z)",
    "note": "Caveats from the manual MS2 review",
}
for g in GROUPS:
    KEY[f"n_detected_{g}"] = f"Replicates (of 3) with a peak picked before gap filling, {g.replace('_', ' ')}"
for g in GROUPS:
    KEY[f"mean_log2_{g}"] = f"Mean log2 abundance (dry-weight normalised, imputed), {g.replace('_', ' ')}"
for col in T.columns:
    if col.startswith("log2fc_"):
        b, a = col[7:].split("_over_")
        KEY[col] = f"log2 fold change, mean log2({b.replace('_', ' ')}) - mean log2({a.replace('_', ' ')}); positive means higher in {b.replace('_', ' ')}"
    elif col.startswith("q_"):
        KEY[col] = f"Benjamini-Hochberg q of the Welch t-test, {col[2:].replace('_', ' ')}; significant at q < 0.05 and |log2FC| > 1"
assert list(KEY) == list(T.columns)

T.to_csv(TABLES / "tableS2_features.csv", index=False)
pd.DataFrame({"column": list(KEY), "description": list(KEY.values())}).to_csv(TABLES / "tableS2_features_columns.csv", index=False)
print("wrote", TABLES / "tableS2_features.csv", T.shape)
print("representatives", T.representative.sum(), "| in-source fragments", T.in_source_fragment.sum(),
      "| MSI 2", (T.msi_level == "2").sum(), "| MSI 3", (T.msi_level == "3").sum(), "| curated", T.name_curated.notna().sum())
