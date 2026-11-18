"""Label features with MZmine's native feature grouping and ion identities."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

NS = "{http://graphml.graphdrawing.org/xmlns}"
R_MIN = 0.7
VOID_RT = 1.0


def read_graphml_edges(path):
    root = ET.parse(path).getroot()
    keys = {k.get("id"): k.get("attr.name") for k in root.iter(NS + "key")}
    rows = [{**{keys[d.get("key")]: d.text for d in e.findall(NS + "data")},
             "s": e.get("source"), "t": e.get("target")} for e in root.iter(NS + "edge")]
    e = pd.DataFrame(rows)
    return e[e.s.str.isdigit() & e.t.str.isdigit()].astype({"s": int, "t": int})


def relation_sets(rel):
    """(inferred [M+H]+ ids, derived ids, loss/isotope ids) from a feature_relations table."""
    mh = set(rel.loc[rel.relation.str.endswith("/[M+H]+", na=False), "parent"].astype(int))
    return mh, set(rel.feature_id), set(rel.loc[rel.role.isin(["loss", "isotope"]), "feature_id"])


def pick_representative(members, height, mh, confident, derived, has_ms2, fragments):
    """Representative of one group; ``mh`` lists the members known to be [M+H]+."""
    if mh:
        rep = max(mh, key=lambda f: height[f])
        if rep not in confident:
            better = [f for f in members if f in confident and f not in fragments and height[f] > height[rep]]
            if better:
                rep = max(better, key=lambda f: height[f])
        return rep
    pool = [f for f in members if f not in derived] or list(members)
    pool = [f for f in pool if f in confident] or pool
    pool = [f for f in pool if f in has_ms2] or pool
    return max(pool, key=lambda f: height[f])


def add_independent(out, table, derived):
    """Representatives for group members that track none of the group's representatives."""
    for _, m in out[out.group_id.notna()].groupby("group_id"):
        kept = [f for f in m.feature_id[m.representative] if f in table.index]
        for f in m.sort_values("height", ascending=False).feature_id:
            if f in kept or f in derived or f not in table.index:
                continue
            if all(np.corrcoef(table.loc[f], table.loc[k])[0, 1] < R_MIN for k in kept):
                kept.append(f)
                out.loc[out.feature_id == f, "representative"] = True


def main(data_dir, out_tsv, relations_tsv=None, annotations=None, feature_table=None):
    data_dir = Path(data_dir)
    stem = next(s for s in (p.name.replace("_full_feature_table.csv", "")
                            for p in sorted(data_dir.glob("*_full_feature_table.csv")))
                if (data_dir / f"{s}_networks_iimn.graphml").exists())
    ft = pd.read_csv(data_dir / f"{stem}_full_feature_table.csv", low_memory=False,
                     usecols=["id", "mz", "rt", "height", "fragment_scans", "ion_identities:iin_id",
                              "ion_identities:ion_identities"]).set_index("id")
    ft = ft.rename(columns={"ion_identities:iin_id": "iin_id", "ion_identities:ion_identities": "ion"})
    edges = read_graphml_edges(data_dir / f"{stem}_networks_iimn.graphml")
    corr = edges[edges["type"] == "MS1 shape correlation"]

    rel_mh, derived, fragments = (relation_sets(pd.read_csv(relations_tsv, sep="\t")) if relations_tsv
                                  else (set(), set(), set()))
    confident = set()
    if annotations is not None:
        merged = pd.read_parquet(annotations)
        confident = set(merged.index[merged.confidence.notna()])
    has_ms2 = set(ft.index[ft.fragment_scans.fillna(0) > 0])

    G = nx.Graph()
    G.add_edges_from(zip(corr.s, corr.t))
    rows = []
    for gid, comp in enumerate(sorted(nx.connected_components(G), key=len, reverse=True)):
        members = sorted(comp)
        mh = [f for f in members if ft.at[f, "ion"] == "[M+H]+"] or [f for f in members if f in rel_mh]
        rep = pick_representative(members, ft.height, mh, confident, derived, has_ms2, fragments)
        dens = round(nx.density(G.subgraph(members)), 3)
        for f in members:
            ion = ft.at[f, "ion"]
            role = "iin:" + ion if isinstance(ion, str) else "grouped"
            rows.append((f, gid, len(members), dens, role, f == rep))
    grouped = {r[0] for r in rows}
    rows += [(f, None, 1, None, "singleton", True) for f in ft.index if f not in grouped]
    out = pd.DataFrame(rows, columns=["feature_id", "group_id", "group_size", "group_density",
                                      "role", "representative"])
    out = out.join(ft[["mz", "rt", "height", "iin_id"]], on="feature_id").sort_values(
        ["group_id", "mz"], na_position="last")
    if feature_table is not None:
        table = pd.read_parquet(feature_table)
        add_independent(out, table, derived)
        rel = pd.read_csv(relations_tsv, sep="\t")
        void = rel.feature_id[(rel.role == "loss") & (rel.rt < VOID_RT)]
        out.loc[out.feature_id.isin(void) & out.feature_id.isin(table.index), "representative"] = True
    Path(out_tsv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_tsv, sep="\t", index=False)

    role_short = out.role.where(~out.role.str.startswith("iin:"), "iin")
    print(f"{len(ft):,} features; {out.group_id.nunique():,} groups; {len(grouped):,} grouped; "
          f"{out.representative.sum():,} representatives")
    print("roles:", role_short.value_counts().to_dict())
    print("ion identities:", out.role[out.role.str.startswith("iin:")].str[4:].value_counts().to_dict())
    print("wrote", out_tsv)


if __name__ == "__main__":
    main(*sys.argv[1:6])
