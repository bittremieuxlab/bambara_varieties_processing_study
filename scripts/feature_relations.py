"""Name MZmine's MS1 correlation edges by their mass difference."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from feature_groups import read_graphml_edges

TOL = 0.003
MS2_TOL = 0.01
ISF_MAX_DRT = 0.02
VOID_RT = 1.0
MIN_SHARED = 5
MIN_R, MAX_RATIO_CV = 0.7, 0.15
NULL_SHIFTS = [-7, -5, -3, -2, -1, 1, 2, 3, 5, 7]

RULES = [
    ("13C", 1.00336, "isotope"),
    ("13C2", 2.00671, "isotope"),
    ("[M+Na]+/[M+H]+", 21.98194, "adduct"),
    ("[M+K]+/[M+H]+", 37.95588, "adduct"),
    ("[M+K]+/[M+Na]+", 15.97394, "adduct"),
    ("[M-H+2Na]+/[M+H]+", 43.96389, "adduct"),
    ("NH3 loss or [M+NH4]+/[M+H]+", 17.02655, "ambiguous"),
    ("-H2O", 18.01056, "loss"),
    ("-2H2O", 36.02113, "loss"),
    ("-CO", 27.99491, "loss"),
    ("-C2H4", 28.03130, "loss"),
    ("-CH2O", 30.01056, "loss"),
    ("-CO2", 43.98983, "loss"),
    ("-HCOOH", 46.00548, "loss"),
    ("-acetyl", 42.01056, "loss"),
    ("-malonyl", 86.00039, "loss"),
    ("-pentose", 132.04226, "loss"),
    ("-deoxyhexose", 146.05791, "loss"),
    ("-coumaroyl", 146.03678, "loss"),
    ("-galloyl", 152.01096, "loss"),
    ("-hexose", 162.05282, "loss"),
    ("-caffeoyl", 162.03169, "loss"),
    ("-glucuronide", 176.03209, "loss"),
    ("-feruloyl", 176.04734, "loss"),
    ("-acetylhexose", 204.06339, "loss"),
    ("-malonylhexose", 248.05322, "loss"),
    ("-rutinose", 308.11113, "loss"),
    ("-2 hexose", 324.10564, "loss"),
]
KIND_PRIORITY = {"isotope": 0, "adduct": 1, "loss": 2}

SUGARS = {"Hex": 162.05282, "dHex": 146.05791, "Pent": 132.04226, "GlcA": 176.03209, "DDMP": 126.03169}
H2O = 18.01056


def chain_rules():
    """0-4 sugar units + 0-3 H2O as losses, simplest name first, skipping masses RULES already has."""
    taken = [r[1] for r in RULES]
    out = []
    for k, w in sorted(itertools.product(range(5), range(4)), key=sum):
        for combo in itertools.combinations_with_replacement(sorted(SUGARS), k):
            mass = sum(SUGARS[u] for u in combo) + w * H2O
            if (k or w) and all(abs(mass - m) >= TOL for m in taken):
                out.append(("-" + " + ".join(list(combo) + ([f"{w} H2O" if w > 1 else "H2O"] if w else [])), mass, "loss"))
                taken.append(mass)
    return out


def coeluting_pairs(ft, known):
    """light/heavy pairs with apexes within ISF_MAX_DRT, outside the void, not already in ``known``."""
    f = ft[ft.rt >= VOID_RT].sort_values("rt")
    rt, ids = f.rt.values, f.index.values
    seen = set(zip(known.light, known.heavy))
    rows = []
    for i in range(len(f)):
        j = i + 1
        while j < len(f) and rt[j] - rt[i] <= ISF_MAX_DRT:
            a, b = (ids[i], ids[j]) if ft.mz[ids[i]] < ft.mz[ids[j]] else (ids[j], ids[i])
            if (a, b) not in seen:
                rows.append((a, b))
            j += 1
    return pd.DataFrame(rows, columns=["light", "heavy"])


def match(delta):
    """Rule index for each |delta| (-1 if none)."""
    d = np.abs(np.asarray(delta, float))[:, None] - np.array([r[1] for r in RULES])[None, :]
    hit = np.abs(d) < TOL
    return np.where(hit.any(1), hit.argmax(1), -1)


def main(data_dir, project_dir, extended=False):
    data_dir, project_dir = Path(data_dir), Path(project_dir)
    stem = next(data_dir.glob("*_networks_iimn.graphml")).name.replace("_networks_iimn.graphml", "")
    full = pd.read_csv(data_dir / f"{stem}_full_feature_table.csv", low_memory=False).set_index("id")
    ft = full[["mz", "rt"]]
    state_cols = [c for c in full.columns if c.endswith(":feature_state")]
    detected = full[state_cols].eq("DETECTED").values
    height = full[[c.replace(":feature_state", ":height") for c in state_cols]].values
    row = {f: i for i, f in enumerate(full.index)}
    ms2 = pd.read_parquet(project_dir / "spectra" / "ms2_spectra.parquet")["mz"]
    if extended:
        RULES.extend(chain_rules())

    edges = read_graphml_edges(data_dir / f"{stem}_networks_iimn.graphml")
    e = edges[edges["type"] == "MS1 shape correlation"][["s", "t", "score"]].copy()
    e["r"] = e.pop("score").astype(float)
    swap = ft.loc[e.s, "mz"].values > ft.loc[e.t, "mz"].values
    e["light"] = np.where(swap, e.t, e.s)
    e["heavy"] = np.where(swap, e.s, e.t)
    e = e.drop(columns=["s", "t"])
    e["delta_mz"] = (ft.loc[e.heavy, "mz"].values - ft.loc[e.light, "mz"].values).round(5)
    e["rt"] = ft.loc[e.light, "rt"].values.round(3)
    if extended:
        e["source"] = "MS1 correlation"
        co = coeluting_pairs(ft, e)
        co["delta_mz"] = (ft.loc[co.heavy, "mz"].values - ft.loc[co.light, "mz"].values).round(5)
        i = match(co.delta_mz)
        is_co_loss = (i >= 0) & np.array([RULES[k][2] == "loss" if k >= 0 else False for k in i])
        co_null = [(match(co.delta_mz + s) >= 0).mean() for s in NULL_SHIFTS]
        print(f"co-eluting pairs not linked by MZmine: {len(co):,}; matching a loss: {is_co_loss.mean():.1%} "
              f"(null {np.mean(co_null):.1%}, range {min(co_null):.1%}-{max(co_null):.1%})")
        co = co[is_co_loss].assign(r=np.nan, rt=lambda d: ft.loc[d.light, "rt"].values.round(3), source="co-elution")
        e = pd.concat([e, co], ignore_index=True)
    idx = match(e.delta_mz)
    e["relation"] = [RULES[i][0] if i >= 0 else "" for i in idx]
    e["kind"] = [RULES[i][2] if i >= 0 else "unexplained" for i in idx]

    is_loss = e.kind == "loss"
    e["derived"] = np.where(is_loss, e.light, e.heavy)
    e["parent"] = np.where(is_loss, e.heavy, e.light)
    e.loc[e.kind.isin(["unexplained", "ambiguous"]), ["derived", "parent"]] = -1

    def in_parent_ms2(row):
        if row.parent not in ms2.index:
            return pd.NA
        return bool((np.abs(np.asarray(ms2[row.parent]) - ft.at[row.derived, "mz"]) < MS2_TOL).any())

    e["ms2_support"] = pd.NA
    e.loc[is_loss, "ms2_support"] = e[is_loss].apply(in_parent_ms2, axis=1)
    e = e.sort_values(["kind", "relation", "rt"])[
        ["light", "heavy", "rt", "delta_mz", "r", "kind", "relation", "derived", "parent", "ms2_support"]
        + (["source"] if extended else [])]

    rel = e[e.derived >= 0].copy()
    rel["prio"] = rel.kind.map(KIND_PRIORITY)
    rel = rel.sort_values(["derived", "prio", "r"], ascending=[True, True, False])
    alt = rel.groupby("derived").apply(
        lambda g: "; ".join(f"{p} ({x}, r={r:.2f})" for p, x, r in zip(g.parent, g.relation, g.r)),
        include_groups=False)
    rel = rel.drop_duplicates("derived").set_index("derived")
    rel = rel[["parent", "kind", "relation", "r", "ms2_support"]].rename(columns={"kind": "role"})
    rel["all_parents"] = alt
    rel = ft.join(rel, how="inner")
    rel.index.name = "feature_id"
    def agreement(f, p):
        a, b = row[f], row[int(p)]
        both = detected[a] & detected[b]
        if both.sum() < MIN_SHARED:
            return both.sum(), np.nan, np.nan
        ratio = height[a, both] / height[b, both]
        r = np.corrcoef(np.log2(height[a, both]), np.log2(height[b, both]))[0, 1]
        return both.sum(), round(r, 3), round(ratio.std() / ratio.mean(), 3)

    loss = rel.role == "loss"
    rel[["n_shared", "r_samples", "ratio_cv"]] = np.nan
    rel.loc[loss, ["n_shared", "r_samples", "ratio_cv"]] = [agreement(f, p) for f, p in zip(rel.index[loss], rel.parent[loss])]
    rel["n_shared"] = rel.n_shared.astype("Int64")

    drt = (rel.rt - ft.rt.reindex(rel.parent).values).abs()
    covaries = rel.r_samples.isna() | (rel.r_samples >= MIN_R) | (rel.ratio_cv <= MAX_RATIO_CV)
    rel["isf_confident"] = (loss & rel.ms2_support.eq(True) & (drt <= ISF_MAX_DRT)
                            & (rel.rt >= VOID_RT) & covaries)

    out_dir = project_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    e.to_csv(out_dir / "feature_edges.tsv", sep="\t", index=False)
    rel.to_csv(out_dir / "feature_relations.tsv", sep="\t")

    explained = e.kind != "unexplained"
    null = [(match(e.delta_mz + s) >= 0).mean() for s in NULL_SHIFTS]
    print(f"{len(e):,} MS1 correlation edges; {explained.sum():,} explained ({explained.mean():.1%})")
    print(f"null (delta shifted by whole Da): {np.mean(null):.1%} matched "
          f"(range {min(null):.1%}-{max(null):.1%})")
    print("by relation:", e.relation[explained].value_counts().to_dict())
    print(f"{len(rel):,} derived features:", rel.role.value_counts().to_dict())
    loss = rel[rel.role == "loss"].ms2_support
    print(f"losses with parent MS2: {loss.notna().sum()}; fragment in parent MS2: {(loss == True).sum()}")
    print(f"confident in-source fragments (isf_confident): {rel.isf_confident.sum()}")
    print("wrote", out_dir / "feature_edges.tsv", "and", out_dir / "feature_relations.tsv")


if __name__ == "__main__":
    main(*sys.argv[1:3], extended="--extended" in sys.argv)
