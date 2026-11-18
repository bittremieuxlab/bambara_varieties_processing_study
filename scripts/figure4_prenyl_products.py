"""Prenylated flavonoids, malted vs dehulled (input to Figure S5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
TAB = ROOT / "output" / "tables"
Q, FC, MS2_TOL, MIN_REL = 0.05, 1.0, 0.01, 0.05
C4H8 = 56.06260
PAIR = (2057, 2094)
CONTRASTS = ["red_dehulled_vs_control", "brown_dehulled_vs_control", "red_malted_vs_control",
             "brown_malted_vs_control", "red_malted_vs_dehulled", "brown_malted_vs_dehulled"]

table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
processed = pd.read_parquet(P / "features/feature_table.parquet").index
raw = pd.read_parquet(P / "features/feature_table_raw.parquet")
meta = pd.read_parquet(P / "features/metadata.parquet")
ms2 = pd.read_parquet(P / "spectra/ms2_spectra.parquet")
rel = pd.read_csv(P / "analysis/feature_relations.tsv", sep="\t", index_col=0)
nodes = pd.read_parquet(P / "network/nodes.parquet")
S = {c: pd.read_parquet(P / "stats" / f"{c}.parquet") for c in CONTRASTS}

print("1. median log2FC of all tested features vs control (dry-weight normalised)")
for c in CONTRASTS[:4]:
    print(f"   {c:28s} {S[c].log2fc.median():+.2f}")

ag = pd.read_csv(ROOT / "output" / "tables" / "figure4_aglycone_patterns.csv", index_col=0)
ag = ag[ag.excluded.isna() & ag.conjugate.astype(str).str.contains("prenyl")]
pres = raw.loc[ag.index].T.groupby(meta.group.reindex(raw.columns).values).apply(lambda x: x.notna().sum()).T
print("\n2. prenylated flavonoids: replicates with raw signal per group (of 3)")
print(pres.assign(label=ag.label).to_string())

skip = set(table.index[table.isf_confident.fillna(False).astype(bool)]) | set(rel.index[rel.role.isin(["adduct", "isotope"])])
pathway = pd.read_parquet(P / "annotations/merged.parquet").npc_pathway
shikimate = set(pathway.index[pathway.str.contains("Shikimates and Phenylpropanoids", na=False)])
rows = []
for f, s in ms2.iterrows():
    if f not in processed or f in skip or f not in shikimate:
        continue
    mz, inten = np.asarray(s.mz), np.asarray(s.intensity)
    hit = np.abs(mz - (table.mz[f] - C4H8)) < MS2_TOL
    if hit.any() and (inten[hit] / inten.max()).max() >= MIN_REL:
        rows.append(dict(feature_id=f, mz=round(table.mz[f], 4), rt=table.rt[f],
                         c4h8_loss_rel=round((inten[hit] / inten.max()).max(), 2),
                         family=nodes.component_id.get(f), npc_class=table.npc_class.get(f),
                         compound_name=table.compound_name.get(f),
                         **{f"log2fc_{c}": round(S[c].log2fc.get(f), 2) for c in CONTRASTS},
                         **{f"q_{c}": S[c].p_adj.get(f) for c in CONTRASTS[4:]}))
p = pd.DataFrame(rows).set_index("feature_id")


def mvd(f):
    s = [np.sign(p.at[f, f"log2fc_{v}_malted_vs_dehulled"]) if p.at[f, f"q_{v}_malted_vs_dehulled"] < Q
         and abs(p.at[f, f"log2fc_{v}_malted_vs_dehulled"]) > FC else 0 for v in ["red", "brown"]]
    return {2: "malt>> (both)", -2: "dehull>> (both)"}.get(sum(s), "varieties disagree" if s[0] * s[1] < 0
                                                         else "one variety" if any(s) else "no difference")


p["malted_vs_dehulled"] = [mvd(f) for f in p.index]
up_both = (p[[f"log2fc_{c}" for c in CONTRASTS[:4]]] > FC).all(axis=1)
p["up_with_both_processes"] = up_both
TAB.mkdir(exist_ok=True)
p.sort_values(["malted_vs_dehulled", "rt"]).to_csv(TAB / "figure4_prenyl_products.csv")
print(f"\n3. features with a C4H8 loss >= {MIN_REL:.0%} in MS2: {len(p)}; up > 2-fold in red and brown, dehulled and "
      f"malted: {up_both.sum()}")
print("   malted vs dehulled, all:", p.malted_vs_dehulled.value_counts().to_dict())
print("   malted vs dehulled, up with both processes:", p[up_both].malted_vs_dehulled.value_counts().to_dict())
cols = ["mz", "rt", "npc_class", "log2fc_red_malted_vs_dehulled", "log2fc_brown_malted_vs_dehulled"]
for call in ["dehull>> (both)", "malt>> (both)"]:
    print(f"   {call}:")
    print(p[p.malted_vs_dehulled == call][cols].assign(
        name=p.compound_name.astype(str).str.slice(0, 30)).to_string(header=False))
print("   psoralidin (2322):", p.loc[2322, cols[3:]].to_dict(), p.malted_vs_dehulled[2322])

print("\n4. pair 2057 / 2094")
for f in PAIR:
    s = ms2.loc[f]
    top = pd.DataFrame({"mz": s.mz, "rel": np.asarray(s.intensity) / np.max(s.intensity)}).nlargest(4, "rel")
    has255 = bool((np.abs(np.asarray(s.mz) - 255.0652) < MS2_TOL).any())
    print(f"   {f}: m/z {table.mz[f]:.4f}, RT {table.rt[f]:.2f}; top MS2 {top.round(3).values.tolist()}; "
          f"daidzein ion 255.065 present: {has255}; malted - dehulled red "
          f"{p.at[f, 'log2fc_red_malted_vs_dehulled']:+.1f} (q {p.at[f, 'q_red_malted_vs_dehulled']:.3g}), brown "
          f"{p.at[f, 'log2fc_brown_malted_vs_dehulled']:+.1f} (q {p.at[f, 'q_brown_malted_vs_dehulled']:.3g})")
print(f"   mass difference {table.mz[PAIR[0]] - table.mz[PAIR[1]]:.4f} (2H = 2.0157)")
