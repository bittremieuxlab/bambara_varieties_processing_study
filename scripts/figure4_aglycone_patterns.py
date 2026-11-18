"""Flavonoid aglycone cores and their conjugates, with log2FC per contrast (input to Figure S5)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
TAB = ROOT / "output" / "tables"
Q, FC = 0.05, 1.0
CORES = {
    "quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "kaempferol": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "myricetin": "O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12",
    "isorhamnetin": "O=c1c(O)c(-c2ccc(O)c(OC)c2)oc2cc(O)cc(O)c12",
    "luteolin": "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "apigenin": "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "daidzein": "O=c1c(-c2ccc(O)cc2)coc2cc(O)ccc12",
    "genistein": "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "glycitein": "O=c1c(-c2ccc(O)cc2)coc2cc(O)c(OC)cc12",
    "formononetin": "O=c1c(-c2ccc(OC)cc2)coc2cc(O)ccc12",
    "calycosin": "O=c1c(-c2ccc(OC)c(O)c2)coc2cc(O)ccc12",
    "biochanin A": "O=c1c(-c2ccc(OC)cc2)coc2cc(O)cc(O)c12",
    "liquiritigenin": "O=C1CC(c2ccc(O)cc2)Oc2cc(O)ccc21",
    "naringenin": "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "eriodictyol": "O=C1CC(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c21",
    "garbanzol": "O=C1C(O)C(c2ccc(O)cc2)Oc2cc(O)ccc21",
    "fustin": "O=C1C(O)C(c2ccc(O)c(O)c2)Oc2cc(O)ccc21",
    "dihydrokaempferol": "O=C1C(O)C(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "taxifolin": "O=C1C(O)C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c21",
    "catechin": "OC1Cc2c(O)cc(O)cc2OC1c1ccc(O)c(O)c1",
    "gallocatechin": "OC1Cc2c(O)cc(O)cc2OC1c1cc(O)c(O)c(O)c1",
    "dihydrodaidzein": "O=C1C(c2ccc(O)cc2)COc2cc(O)ccc21",
    "equol": "Oc1ccc(C2COc3cc(O)ccc3C2)cc1",
    "coumestrol": "O=c1oc2cc(O)ccc2c2oc3cc(O)ccc3c12",
    "hispidol": "O=C1C(=Cc2ccc(O)cc2)Oc2cc(O)ccc21",
    "isoliquiritigenin": "O=C(C=Cc1ccc(O)cc1)c1ccc(O)cc1O",
}
CORE_MOL = {k: Chem.MolFromSmiles(v) for k, v in CORES.items()}
RESP = ["up in both", "malting only, up", "dehulling only, up", "dehulling only, down", "malting only, down",
        "down in both", "opposite", "mixed", "unchanged"]
RESPONSE = {(1, 1): "up in both", (-1, -1): "down in both", (0, 1): "malting only, up", (0, -1): "malting only, down",
            (1, 0): "dehulling only, up", (-1, 0): "dehulling only, down", (1, -1): "opposite", (-1, 1): "opposite"}
MVD = ["higher in malt (both var.)", "higher in malt (one var.)", "higher in dehulled (both var.)",
       "higher in dehulled (one var.)", "varieties disagree", "no difference"]

table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
ann = pd.read_parquet(P / "annotations/merged.parquet")
nodes = pd.read_parquet(P / "network/nodes.parquet")
rel = pd.read_csv(P / "analysis/feature_relations.tsv", sep="\t", index_col=0)
derived_ion = table.index.isin(rel.index[rel.role.isin(["adduct", "isotope"])])
keep = (table.high_confidence.fillna(False).astype(bool) & ~table.isf_confident.fillna(False).astype(bool)
        & ~derived_ion)
smiles = ann.smiles.reindex(table.index[keep]).dropna()
PROTON = 1.007276
sirius = pd.read_parquet(P / "annotations/sirius.parquet")


ION_SHIFT = [PROTON, 22.989218, 18.033823, PROTON - 18.010565]


def fits_any(f, smi):
    m = CalcExactMolWt(Chem.MolFromSmiles(smi))
    return any(abs((table.mz[f] - m - z) / table.mz[f] * 1e6) <= 10 for z in ION_SHIFT)


source = pd.Series("merged", index=smiles.index)
for f in smiles.index:
    alt = sirius.sirius_smiles.get(f)
    if (not fits_any(f, smiles[f]) and isinstance(alt, str) and bool(sirius.sirius_high_confidence.get(f))
            and sirius.sirius_adduct.get(f) == "[M + H]+"):
        smiles[f], source[f] = alt, "sirius (merged structure fits no positive ion)"


TAGS = {
    "pyranose": "[C;R;!a]1[C;R]([OX2])[C;R]([OX2])[C;R]([OX2])[C;R]O1",
    "furanose": "[C;R;!a]1[C;R]([OX2])[C;R]([OX2])[C;R]O1",
    "malonyl": "[OX2]C(=O)[CH2]C(=O)[OX2,OX1-]",
    "acetyl": "[CH3]C(=O)[OX2][#6]",
    "prenyl": "[CH2;!R]C=C([CH3])[CH3]",
    "cyclised prenyl": "[C;R;X4]([CH3])([CH3])[O;R]",
    "methoxy": "[CH3][OX2]c",
    "isopentyl": "[CH2;!R][CH2;!R][CH1;!R]([CH3])[CH3]",
    "flavan": "c1ccc(cc1)[CX4;R]1[OX2]c2ccccc2[CX4][CX4]1",
}
TAG_Q = {k: Chem.MolFromSmarts(v) for k, v in TAGS.items()}


def conjugate_of(smi, core):
    """Tags for what the structure carries beyond its core."""
    mol = Chem.MolFromSmiles(smi)
    n = {k: len(mol.GetSubstructMatches(q)) for k, q in TAG_Q.items()}
    tags = []
    sugars = n["pyranose"] + n["furanose"]
    if sugars:
        tags.append(f"{sugars} glycoside" if sugars > 1 else "glycoside")
    for k in ["malonyl", "acetyl"]:
        if n[k]:
            tags.append(k)
    if n["prenyl"] or n["cyclised prenyl"] or n["isopentyl"]:
        tags.append("prenyl")
    if n["methoxy"] > len(CORE_MOL[core].GetSubstructMatches(TAG_Q["methoxy"])):
        tags.append("O-methyl")
    if n["flavan"] >= 2:
        tags.append("oligomer")
    extra = Counter(a.GetSymbol() for a in mol.GetAtoms()) - Counter(a.GetSymbol() for a in CORE_MOL[core].GetAtoms())
    if not tags and set(extra) == {"O"}:
        tags.append("hydroxy")
    return " + ".join(tags) or "other"


def core_of(smi):
    """Largest matching core and whether the structure is the bare aglycone."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    best = None
    for name, q in CORE_MOL.items():
        methyls = [a.GetIdx() for a in q.GetAtoms() if a.GetSymbol() == "C" and a.GetDegree() == 1]
        for match in mol.GetSubstructMatches(q):
            if all(mol.GetAtomWithIdx(match[i]).GetDegree() == 1 for i in methyls):
                if best is None or q.GetNumAtoms() > CORE_MOL[best].GetNumAtoms():
                    best = name
                break
    if best is None:
        return None, None
    return best, "free aglycone" if mol.GetNumHeavyAtoms() == CORE_MOL[best].GetNumAtoms() else "derivative"


rows = [(f, *core_of(s)) for f, s in smiles.items()]
d = pd.DataFrame(rows, columns=["feature_id", "core", "form"]).dropna().set_index("feature_id")
d["conjugate"] = [("" if fm == "free aglycone" else conjugate_of(smiles[f], c)) for f, c, fm in
                  zip(d.index, d.core, d.form)]
d["mz"] = table.mz.reindex(d.index).round(4)
d["rt"] = table.rt.reindex(d.index).round(2)
d["compound_name"] = table.compound_name.reindex(d.index)
d["formula"] = ann.mol_formula.reindex(d.index)
d["structure_source"] = source.reindex(d.index)
d.loc[d.structure_source != "merged", "compound_name"] = sirius.sirius_compound_name.reindex(d.index)

NOT_A_COMPOUND = {1164: "fragment of rutin 1154 (-Hex; in its MS2)", 1165: "fragment of rutin 1154 (-dHex; MS2 audit)",
                  1062: "fragment of myricetin glycoside 1058 (-Hex; in its MS2)",
                  1272: "fragment of 1275 (-Hex; in its MS2)"}
MS2_CONTRADICTS = {1283: "MS2 differs from naringenin 1511 (123, 107, 163); C15H12O5 isomer, MSI 3"}
processed = pd.read_parquet(P / "features/feature_table.parquet").index
d["ppm"] = [round((d.mz[f] - CalcExactMolWt(Chem.MolFromSmiles(smiles[f])) - PROTON) / d.mz[f] * 1e6, 1) for f in d.index]
d["excluded"] = ""
d.loc[~d.index.isin(processed), "excluded"] = "no statistics: picked in < 2 replicates of every group"
d.loc[(d.excluded == "") & (d.ppm.abs() > 10), "excluded"] = "structure's [M+H]+ > 10 ppm from the feature"
for f, why in {**NOT_A_COMPOUND, **MS2_CONTRADICTS}.items():
    if f in d.index and d.excluded[f] == "":
        d.loc[f, "excluded"] = why

NAME = {1154: "rutin", 1247: "spiraeoside", 1454: "quercetin 7-O-rhamnoside", 1484: "quercetin", 1105: "gossypin",
        858: "daidzin", 761: "daidzein diglucoside", 1498: "daidzein", 1256: "malonyldaidzin", 1314: "genistin",
        1567: "genistein", 522: "catechin", 779: "epicatechin (by RT)", 500: "procyanidin B2",
        884: "procyanidin A2", 273: "epigallocatechin", 893: "taxifolin", 1277: "dihydroisorhamnetin",
        1511: "naringenin", 1146: "naringenin malonylglucoside", 2057: "3'-prenyldaidzein", 2001: "abyssinone II",
        938: "formononetin diglucoside", 1495: "calycosin", 1114: "calycosin glucoside", 1210: "quercetin rhamnoside-arabinoside",
        1249: "hyperoside", 745: "paeonoside", 1128: "myricetin pentoside", 1375: "isorhamnetin 3-O-glucoside",
        1040: "dihydroisorhamnetin isomer", 563: "dihydroquercetin isomer", 1016: "dihydroquercetin isomer",
        1386: "quercetin hexoside-deoxyhexoside isomer", 1324: "quercetin hexoside isomer",
        1046: "daidzein hexoside isomer", 1200: "daidzein hexoside isomer", 1044: "malonyldaidzin isomer",
        1203: "genistein hexoside isomer", 870: "genistein hexoside isomer", 1283: "naringenin isomer",
        1359: "naringenin malonylglucoside isomer", 672: "B-type procyanidin dimer", 805: "B-type procyanidin dimer",
        1047: "B-type procyanidin dimer", 404: "catechin hexoside isomer", 598: "catechin hexoside isomer",
        1740: "prenyl malonyldaidzin", 1570: "prenyl dihydrokaempferol glycoside (fellavine)",
        2097: "licoflavanone", 971: "methoxy-eriodictyol glycoside", 1259: "kaempferol hexoside-deoxyhexoside",
        838: "quercetin dihexoside", 1269: "quercetin malonylhexoside", 961: "fustin", 1070: "garbanzol",
        774: "dihydrokaempferol", 1595: "catechin-flavan dimer", 960: "spiro-flavan", 867: "EGC-EC A-type dimer",
        231: "gallocatechin hexoside", 1648: "methoxy-quercetin deoxyhexoside", 2094: "corylin",
        
        1899: "5-deoxykievitone", 1437: "dihydrodaidzein", 1368: "demethylvestitol", 1703: "coumestrol",
        2322: "psoralidin", 1665: "prenyl isoliquiritigenin glucoside", 769: "tetrahydroxyaurone glucoside",
        975: "tetrahydroxyaurone glucoside isomer", 1243: "dihydroxy-methoxyaurone", 1623: "trihydroxy-methoxyaurone"}
d["label"] = [NAME.get(f, "") for f in d.index]


def signs(name, varieties):
    return pd.concat([np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0).rename(v)
                      for v, s in ((v, pd.read_parquet(P / "stats" / f"{v}_{name}.parquet").reindex(d.index))
                                   for v in varieties)], axis=1)


def majority(sig):
    m = sig.mean(axis=1)
    return np.sign(m).where(m.abs() > 0.5, 0)


def any_variety(sig):
    up, down = (sig == 1).any(axis=1), (sig == -1).any(axis=1)
    return pd.Series(np.where(up & down, 9, np.where(up, 1, np.where(down, -1, 0))), index=sig.index)


sD, sM = signs("dehulled_vs_control", ["red", "brown"]), signs("malted_vs_control", ["red", "brown"])
D, M = majority(sD), majority(sM)
changed = (D != 0) | (M != 0)
D = D.where((D != 0) | ~changed, any_variety(sD))
M = M.where((M != 0) | ~changed, any_variety(sM))
d["response"] = ["mixed" if 9 in (a, b) else RESPONSE.get((a, b), "unchanged") for a, b in zip(D, M)]
mvd = signs("malted_vs_dehulled", ["red", "brown"])
n_sig = mvd.red + mvd.brown
d["malted_vs_dehulled"] = np.select(
    [mvd.red * mvd.brown == -1, n_sig == 2, n_sig == 1, n_sig == -2, n_sig == -1],
    ["varieties disagree", "higher in malt (both var.)", "higher in malt (one var.)",
     "higher in dehulled (both var.)", "higher in dehulled (one var.)"], "no difference")
for name, vs in [("dehulled_vs_control", ["red", "brown"]), ("malted_vs_control", ["red", "cream", "brown"]),
                 ("malted_vs_dehulled", ["red", "brown"])]:
    for v in vs:
        d[f"log2fc_{v}_{name}"] = pd.read_parquet(P / "stats" / f"{v}_{name}.parquet").log2fc.reindex(d.index).round(2)
d["family"] = nodes.component_id.reindex(d.index).values
TAB.mkdir(exist_ok=True)
d.sort_values(["core", "form", "rt"]).to_csv(TAB / "figure4_aglycone_patterns.csv")

short = {"up in both": "up both", "malting only, up": "malt up", "dehulling only, up": "dehull up",
         "dehulling only, down": "dehull down", "malting only, down": "malt down", "down in both": "down both"}
print(f"{keep.sum()} high-confidence features (no ISF, adduct or isotope ion); {len(smiles)} with a structure; {len(d)} on a flavonoid core")
print(f"excluded {(d.excluded != '').sum()}:")
for f, x in d[d.excluded != ""].iterrows():
    print(f"   {f:5d} {str(x.compound_name)[:40]:40s} {x.excluded}")
d = d[d.excluded == ""]
print(f"kept {len(d)}")
for core in CORES:
    g = d[d.core == core]
    if g.empty:
        continue
    print(f"\n== {core}: {len(g)}")
    for form, gf in g.groupby("form"):
        r = gf.response.value_counts().reindex(RESP, fill_value=0)
        m = gf.malted_vs_dehulled.value_counts().reindex(MVD[:5], fill_value=0)
        print(f"   {form:14s} {len(gf):3d} | " + ", ".join(f"{short.get(k, k)} {v}" for k, v in r.items() if v)
              + " || malt vs dehull: " + (", ".join(f"{k} {v}" for k, v in m.items() if v) or "none"))
    for f, x in g.sort_values(["form", "rt"]).iterrows():
        print(f"      {f:5d} {x.form[:4]} {x.conjugate[:18]:18s} {x.mz:9.4f} {x.rt:5.2f} {str(x.formula):11s} {(x.label or str(x.compound_name))[:38]:38s} "
              f"{x.response:20s} {x.malted_vs_dehulled}")

d["lfc_dehulled"] = d[["log2fc_red_dehulled_vs_control", "log2fc_brown_dehulled_vs_control"]].mean(axis=1)
d["lfc_malted"] = d[[f"log2fc_{v}_malted_vs_control" for v in ["red", "brown"]]].mean(axis=1)
d["lfc_malted_vs_dehulled"] = d[["log2fc_red_malted_vs_dehulled", "log2fc_brown_malted_vs_dehulled"]].mean(axis=1)
d["group"] = np.where(d.form == "free aglycone", "free aglycone", d.conjugate)
print("\n\n== by core and conjugate: n | responses | malted vs dehulled | median log2FC dehulled / malted / malt-vs-dehull")
d["core_order"] = d.core.map({c: i for i, c in enumerate(CORES)})
for (_, core, grp), g in d.sort_values(["core_order", "group"]).groupby(["core_order", "core", "group"], sort=False):
    r = g.response.value_counts().reindex(RESP, fill_value=0)
    m = g.malted_vs_dehulled.value_counts().reindex(MVD[:5], fill_value=0)
    mshort = {MVD[0]: "malt>>", MVD[1]: "malt>", MVD[2]: "dehull>>", MVD[3]: "dehull>", MVD[4]: "disagree"}
    print(f"{core:17s} {grp:26s} {len(g):3d} | " + ", ".join(f"{short.get(k, k)} {v}" for k, v in r.items() if v).ljust(38)
          + " | " + (", ".join(f"{mshort[k]} {v}" for k, v in m.items() if v) or "-").ljust(22)
          + f" | {g.lfc_dehulled.median():+5.1f} / {g.lfc_malted.median():+5.1f} / {g.lfc_malted_vs_dehulled.median():+5.1f}")
