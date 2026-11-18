"""Named molecular families of Figure 4a and their responses (input to Table S2)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
TAB = ROOT / "output" / "tables"
Q, FC = 0.05, 1.0
FAMILY = {17: "fatty acyls, glycerolipids", 12: "oleanane triterpenoids", 36: "soyasaponins (b)",
          10: "flavonoid glycosides", 1: "lyso-PEs", 43: "diterpenoids (c)", 24: "lyso-PCs", 45: "PCs", 13: "PIs",
          2: "flavan-3-ols", 52: "prenyl flavonoids (d)", 134: "dihydroflavonols", 8: "daidzein (d)",
          135: "procyanidins", 53: "purine nucleosides (e)", 75: "peptides (e)"}
RESP = ["up in both", "malting only, up", "dehulling only, up", "dehulling only, down", "malting only, down",
        "down in both", "opposite", "mixed", "unchanged"]
MVD = ["higher in malt (both var.)", "higher in malt (one var.)", "higher in dehulled (both var.)",
       "higher in dehulled (one var.)", "varieties disagree", "no difference"]
RESPONSE = {(1, 1): "up in both", (-1, -1): "down in both", (0, 1): "malting only, up", (0, -1): "malting only, down",
            (1, 0): "dehulling only, up", (-1, 0): "dehulling only, down", (1, -1): "opposite", (-1, 1): "opposite"}

nodes = pd.read_parquet(P / "network/nodes.parquet")
table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
isf = table.isf_confident.fillna(False).astype(bool)
processed = pd.read_parquet(P / "features/feature_table.parquet").index
d = nodes.loc[nodes.component_id.isin(FAMILY) & ~isf.reindex(nodes.index).fillna(False).values, ["component_id"]]
n_filtered = pd.Series(~d.index.isin(processed), index=d.index).groupby(d.component_id).sum()
d = d[d.index.isin(processed)]
d["family"] = d.component_id.map(FAMILY)
for c in ["npc_superclass", "npc_class"]:
    d[c] = table[c].reindex(d.index).str.split("|").str[0]
d["high_confidence"] = table.high_confidence.reindex(d.index).fillna(False).astype(bool)
d["compound_name"] = table.compound_name.reindex(d.index)
d["annotation_source"] = table.annotation_source.reindex(d.index)


def signs(treatment, varieties):
    return pd.concat([np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0).rename(v)
                      for v, s in ((v, pd.read_parquet(P / "stats" / f"{v}_{treatment}_vs_control.parquet")
                                    .reindex(d.index)) for v in varieties)], axis=1)


def majority(sig):
    m = sig.mean(axis=1)
    return np.sign(m).where(m.abs() > 0.5, 0)


def any_variety(sig):
    up, down = (sig == 1).any(axis=1), (sig == -1).any(axis=1)
    return pd.Series(np.where(up & down, 9, np.where(up, 1, np.where(down, -1, 0))), index=sig.index)


sD, sM = signs("dehulled", ["red", "brown"]), signs("malted", ["red", "cream", "brown"])
D, M = majority(sD), majority(sM)
changed = (D != 0) | (M != 0)
D = D.where((D != 0) | ~changed, any_variety(sD))
M = M.where((M != 0) | ~changed, any_variety(sM))
d["response"] = ["mixed" if 9 in (a, b) else RESPONSE.get((a, b), "unchanged") for a, b in zip(D, M)]
for t, vs in [("dehulled", ["red", "brown"]), ("malted", ["red", "cream", "brown"])]:
    for v in vs:
        d[f"log2fc_{v}_{t}"] = pd.read_parquet(P / "stats" / f"{v}_{t}_vs_control.parquet").log2fc.reindex(d.index).round(2)
mvd = {}
for v in ["red", "brown"]:
    st = pd.read_parquet(P / "stats" / f"{v}_malted_vs_dehulled.parquet").reindex(d.index)
    d[f"log2fc_{v}_malted_vs_dehulled"] = st.log2fc.round(2)
    mvd[v] = np.sign(st.log2fc).where((st.p_adj < Q) & (st.log2fc.abs() > FC), 0)
n_sig = mvd["red"] + mvd["brown"]
d["malted_vs_dehulled"] = np.select(
    [mvd["red"] * mvd["brown"] == -1, n_sig == 2, n_sig == 1, n_sig == -2, n_sig == -1],
    ["varieties disagree", "higher in malt (both var.)", "higher in malt (one var.)",
     "higher in dehulled (both var.)", "higher in dehulled (one var.)"], "no difference")


def short(name):
    """Library / suspect prefixes and adduct suffixes off a compound name."""
    s = re.sub(r"^(Massbank:\S+|NCGC\d+-\d+_\S+?_|Suspect related to )", "", str(name))
    s = re.sub(r"\s*\[M[^\]]*\][+-]?.*$|\s*\(predicted.*$", "", s).strip()
    return s if len(s) <= 45 else s[:42] + "..."


def counts(col, g, top=4):
    v = g[col].fillna("unclassified").value_counts()
    return "; ".join(f"{k} {n}" for k, n in v.head(top).items()) + (f"; +{len(v) - top} more" if len(v) > top else "")


def predominant(g):
    r = g.response.value_counts()
    ch = r.drop(["unchanged", "mixed", "opposite"], errors="ignore")
    if ch.sum() == 0:
        return "no change"
    malt = ch.filter(like="malting only").sum()
    dehull = ch.filter(like="dehulling only").sum()
    both = ch.filter(like="in both").sum()
    up = ch.filter(like="up").sum()
    side = max([("malting", malt), ("dehulling", dehull), ("both", both)], key=lambda x: x[1])[0]
    way = "up" if up > ch.sum() - up else "down" if up < ch.sum() - up else "up = down"
    return f"{side} ({way}); {ch.sum()} of {len(g)} changed"


rows, cls = [], []
for comp, g in d.groupby("component_id", sort=False):
    hc = g[g.high_confidence]
    r = g.response.value_counts().reindex(RESP, fill_value=0)
    rows.append(dict(component_id=comp, family=FAMILY[comp], n_features=int((nodes.component_id == comp).sum()),
                     n_isf_merged=int(isf.reindex(nodes.index[nodes.component_id == comp]).sum()),
                     n_filtered=int(n_filtered.get(comp, 0)), n=len(g),
                     n_high_confidence=len(hc), superclasses=counts("npc_superclass", g),
                     classes=counts("npc_class", g), predominant=predominant(g), **r.to_dict(),
                     **g.malted_vs_dehulled.value_counts().reindex(MVD, fill_value=0).to_dict(),
                     high_confidence_hits="; ".join(sorted({short(x) for x in hc.compound_name.dropna()}))))
    for c, gc in g.groupby(g.npc_class.fillna("unclassified")):
        cls.append(dict(component_id=comp, family=FAMILY[comp], npc_class=c, n=len(gc),
                        predominant=predominant(gc), **gc.response.value_counts().reindex(RESP, fill_value=0).to_dict(),
                        **gc.malted_vs_dehulled.value_counts().reindex(MVD, fill_value=0).to_dict()))

s = pd.DataFrame(rows).set_index("component_id").loc[list(FAMILY)]
c = pd.DataFrame(cls)
TAB.mkdir(exist_ok=True)
s.to_csv(TAB / "figure4_family_summary.csv")
c.to_csv(TAB / "figure4_family_classes.csv", index=False)
d.sort_values(["component_id", "npc_class"]).to_csv(TAB / "figure4_family_features.csv")

pd.set_option("display.width", 250, "display.max_colwidth", 200, "display.max_rows", 300)
for comp, r in s.iterrows():
    print(f"\n== {comp}  {r.family}: {r.n} features ({r.n_features} in GNPS family, {r.n_isf_merged} ISF merged, {r.n_filtered} below prevalence filter); "
          f"{r.n_high_confidence} high-confidence")
    print(f"   superclass: {r.superclasses}\n   class:      {r.classes}\n   response:   {r.predominant} | "
          + ", ".join(f"{k} {r[k]}" for k in RESP if r[k]))
    print("   malted vs dehulled: " + ", ".join(f"{k} {r[k]}" for k in MVD if r[k]))
    print(f"   high-confidence: {r.high_confidence_hits or '-'}")
    sub = c[(c.component_id == comp) & (c.n >= 3) & (c.npc_class != "unclassified")]
    for _, x in sub.iterrows():
        print(f"     class {x.npc_class} ({x.n}): {x.predominant} | malted vs dehulled: "
              + ", ".join(f"{k} {x[k]}" for k in MVD[:5] if x[k]))
