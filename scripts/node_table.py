"""Per-feature node table: annotation, MZmine group, in-source fragments and statistics per contrast."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
FEATURE_TABLE = ROOT / "data" / "bambara_data_noC3" / "bambara_b2dedup_tuned_noC3_full_feature_table.csv"
Q, FC = 0.05, 1.0
NAMES = {"red_malted_vs_control": "red_malted", "red_dehulled_vs_control": "red_dehulled",
         "cream_malted_vs_control": "cream_malted", "brown_malted_vs_control": "brown_malted",
         "brown_dehulled_vs_control": "brown_dehulled", "control_red_vs_cream": "ctrl_cream_over_red",
         "control_red_vs_brown": "ctrl_brown_over_red", "control_cream_vs_brown": "ctrl_brown_over_cream"}

ft = pd.read_csv(FEATURE_TABLE, usecols=["id", "mz", "rt"], low_memory=False).set_index("id")
fg = pd.read_csv(P / "analysis" / "feature_groups.tsv", sep="\t").set_index("feature_id")
ann = pd.read_parquet(P / "annotations" / "merged.parquet")
rel = pd.read_csv(P / "analysis" / "feature_relations.tsv", sep="\t").set_index("feature_id")
isf = rel[rel.isf_confident]

node = pd.DataFrame(index=ft.index.rename("feature_id"))
node["shared name"] = node.index.astype(str)
node["mz"] = ft.mz.round(4)
node["rt"] = ft.rt.round(3)
for col in ["compound_name", "confidence", "annotation_source", "npc_pathway", "npc_superclass", "npc_class"]:
    node[col] = ann[col].reindex(node.index)
node["high_confidence"] = node.confidence.notna()
node["mzmine_group"] = fg.group_id.reindex(node.index).astype("Int64")
node["iin_ion"] = fg.role.reindex(node.index).where(lambda r: r.str.startswith("iin:")).str[4:]
node["isf_confident"] = node.index.isin(isf.index)
node["isf_parent"] = isf.parent.reindex(node.index).astype("Int64")
node["isf_loss"] = isf.relation.reindex(node.index)

for c, short in NAMES.items():
    s = pd.read_parquet(P / "stats" / f"{c}.parquet").reindex(node.index)
    q, lfc = s.p_adj, s.log2fc
    sig = (q < Q) & (lfc.abs() > FC)
    node[f"{short}_log2fc"] = lfc.round(3)
    node[f"{short}_q"] = q
    node[f"{short}_neglog10q"] = (-np.log10(q)).round(3)
    node[f"{short}_sig"] = pd.Series(np.select([sig & (lfc > 0), sig & (lfc < 0)], [1, -1], 0),
                                     index=node.index).astype("Int64").mask(lfc.isna())
    node[f"{short}_log2fc_sig"] = lfc.where(sig).round(3)

node.reset_index().to_csv(P / "analysis" / "cytoscape_node_table.tsv", sep="\t", index=False)
