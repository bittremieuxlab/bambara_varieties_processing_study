"""Figure S4: clustering of process-specific features in the molecular network (label permutation test)."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
STEM = "figS4_network_clustering"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
Q, FC, N_PERM, COELUTE = 0.05, 1.0, 5000, 0.05
VARIETIES = ["red", "brown"]
GROUPS = ["malting only", "dehulling only", "both", "unchanged"]
GCOL = {"malting only": PAL["malted"], "dehulling only": PAL["dehulled"], "both": "#6b6b6b",
        "unchanged": "#d4d4d4"}
MIN_TILE = 3
FAMILY = {1: "phosphatidylethanolamines", 10: "flavonoid and isoflavone glycosides",
          17: "fatty acids and monoacylglycerols", 18: "aflatoxin B1", 75: "peptides",
          311: "O-methylsterigmatocystin", 32: "lyso-PC", 59: "lyso-PE", 74: "lyso-PC (class only)"}
NAMES = {2905: ("lyso-PE 18:1", 0, 6), 2643: ("lyso-PE 18:2", -26, -9), 1046: ("daidzin", 12, 6),
         1203: ("genistin", -14, -10), 1247: ("spiraeoside", -18, 6)}

MM = 1 / 25.4
W, H = 190, 100
FS, FS_SMALL = 7, 6
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def rect(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


def call(st, process):
    """+1 / -1 / 0 per feature."""
    a, b = (st[f"{v}_{process}_vs_control"] for v in VARIETIES)
    sig = [np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0) for s in (a, b)]
    big = [np.sign(s.log2fc).where(s.log2fc.abs() > FC, 0) for s in (a, b)]
    out = pd.Series(0, index=a.index)
    for k in (1, -1):
        out[((sig[0] == k) & (big[1] == k)) | ((sig[1] == k) & (big[0] == k))] = k
    return out


def within(lab, e):
    a, b = lab.reindex(e.feature_id_1).to_numpy(), lab.reindex(e.feature_id_2).to_numpy()
    return {g: int(((a == g) & (b == g)).sum()) for g in GROUPS}


st = {p.stem: pd.read_parquet(p) for p in (P / "stats").glob("*_vs_control.parquet")}
table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
groups = pd.read_csv(P / "analysis/feature_groups.tsv", sep="\t", index_col=0)
rel = pd.read_csv(P / "analysis/feature_edges.tsv", sep="\t")
edges = pd.read_parquet(P / "network/edges.parquet")
assert (st["red_malted_vs_control"].log2fc > 0).equals(
    st["red_malted_vs_control"].mean_b > st["red_malted_vs_control"].mean_a)

M, D = call(st, "malted"), call(st, "dehulled")
isf = table.isf_confident.reindex(M.index).fillna(False).astype(bool)
resp = pd.Series("unchanged", index=M.index)
resp[(M != 0) & (D == 0)] = "malting only"
resp[(M == 0) & (D != 0)] = "dehulling only"
resp[(M != 0) & (D != 0)] = "both"
resp = resp[~isf]

f1, f2 = edges.feature_id_1, edges.feature_id_2
same_group = groups.group_id.reindex(f1).to_numpy() == groups.group_id.reindex(f2).to_numpy()
ion = rel[rel.kind.isin(["adduct", "isotope"])]
ion_pairs = set(map(frozenset, zip(ion.light, ion.heavy)))
is_ion = np.array([frozenset(p) in ion_pairs for p in zip(f1, f2)])
coelute = np.abs(table.rt.reindex(f1).to_numpy() - table.rt.reindex(f2).to_numpy()) < COELUTE
in_resp = (f1.isin(resp.index) & f2.isin(resp.index)).to_numpy()
e = edges[~same_group & ~is_ion & ~coelute & in_resp]
print(f"edges {len(edges)} -> {len(e)}: dropped same MZmine group {same_group.sum()}, adduct/isotope "
      f"{is_ion.sum()}, co-eluting {coelute.sum()}, in-source fragment end {(~in_resp).sum()} (overlapping)")

deg = pd.concat([e.feature_id_1, e.feature_id_2]).value_counts().reindex(resp.index).fillna(0)
lab = resp[deg > 0]
obs = within(lab, e)
rng = np.random.default_rng(0)
perm = pd.DataFrame([within(pd.Series(rng.permutation(lab.to_numpy()), index=lab.index), e)
                     for _ in range(N_PERM)])
summary = pd.DataFrame({"resp": resp, "deg": deg}).groupby("resp").agg(
    n=("deg", "size"), networked=("deg", lambda x: (x > 0).mean()), mean_degree=("deg", "mean")).loc[GROUPS]
summary["observed"] = pd.Series(obs)
summary["expected"] = perm.mean()
summary["ratio"] = summary.observed / summary.expected
summary["p_perm"] = [((perm[g] >= obs[g]).sum() + 1) / (N_PERM + 1) for g in GROUPS]
print(summary.round(3).to_string())
mo = resp[resp == "malting only"].index
print(f"malting only: {(M[mo] == 1).sum()} up, {(M[mo] == -1).sum()} down")
both = resp[resp == "both"].index
print(f"both: {(M[both] != D[both]).sum()} of {len(both)} change in opposite directions")
DIR = M.where(M != 0, D)

r1, r2 = resp.reindex(e.feature_id_1).to_numpy(), resp.reindex(e.feature_id_2).to_numpy()
mm = e[(r1 == "malting only") & (r2 == "malting only")]
core = {k: set(s.feature_id_1) | set(s.feature_id_2) for k, s in mm.groupby("component_id")}
tiles = sorted([k for k, c in core.items() if len(c) >= MIN_TILE], key=lambda k: -len(core[k]))
small = [k for k in core if k not in tiles]
print("tiles:", {k: len(core[k]) for k in tiles})
print("smaller pairs:", {k: (FAMILY.get(k, "unannotated"), sorted(core[k])) for k in small})

fig = plt.figure(figsize=(W * MM, H * MM))

ax = fig.add_axes(rect(25, 30, 36, 62))
for i, g in enumerate(GROUPS):
    lo, hi = np.percentile(perm[g], [2.5, 97.5])
    ax.plot([lo, hi], [i, i], color="#a8a8a8", lw=3.5, solid_capstyle="butt", zorder=1)
    ax.plot(perm[g].mean(), i, "|", color="black", ms=7, mew=0.6, zorder=2)
    ax.scatter(obs[g], i, s=20, color=GCOL[g], edgecolors="black", lw=0.5, zorder=3)
ax.set_xscale("log")
ax.set_xlim(4, 1000)
ax.set_yticks(range(len(GROUPS)), GROUPS)
ax.set_ylim(len(GROUPS) - 0.5, -0.5)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("edges joining two features\nof the same response group")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="black", mew=0.5, ms=4, label="observed"),
                   Line2D([], [], color="#a8a8a8", lw=3.5, label="permuted labels, 95 %"),
                   Line2D([], [], marker="|", ls="", color="black", ms=6, mew=0.6, label="permuted, mean")],
          loc="upper left", bbox_to_anchor=(-0.55, -0.3), frameon=False, handlelength=1.4, labelspacing=0.3)
fig.text(2 / W, (H - 2) / H, "a", fontsize=8, fontweight="bold", va="top")

fig.text(66 / W, (H - 2) / H, "b", fontsize=8, fontweight="bold", va="top")
ncol, tw, th, x0, ytop = 3, 41, 44, 68, H - 6
for j, k in enumerate(tiles):
    r, q = divmod(j, ncol)
    axn = fig.add_axes(rect(x0 + q * tw, ytop - (r + 1) * th, tw - 2, th - 6))
    nodes = core[k] | set(e[e.feature_id_1.isin(core[k])].feature_id_2) | set(e[e.feature_id_2.isin(core[k])].feature_id_1)
    sub = e[e.feature_id_1.isin(nodes) & e.feature_id_2.isin(nodes)]
    g = nx.Graph()
    g.add_edges_from(sub[["feature_id_1", "feature_id_2"]].itertuples(index=False))
    pos = nx.kamada_kawai_layout(g)
    thick = [(a, b) for a, b in g.edges if a in core[k] and b in core[k]]
    nx.draw_networkx_edges(g, pos, ax=axn, edgelist=[x for x in g.edges if x not in thick], width=0.4,
                           edge_color="#9a9a9a")
    nx.draw_networkx_edges(g, pos, ax=axn, edgelist=thick, width=1.2, edge_color=PAL["malted"])
    for mk, sel in (("^", 1), ("v", -1), ("o", 0)):
        ns = [n for n in g if DIR.get(n, 0) == sel]
        nx.draw_networkx_nodes(g, pos, nodelist=ns, ax=axn, node_shape=mk, node_size=16,
                               node_color=[GCOL[resp[n]] for n in ns], edgecolors="black", linewidths=0.4)
    for n in g:
        if n in NAMES:
            name, dx, dy = NAMES[n]
            axn.annotate(name, pos[n], xytext=(dx, dy), textcoords="offset points", ha="center", va="center",
                         fontsize=FS_SMALL, zorder=5,
                         path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
    axn.set_title(FAMILY.get(k, "unannotated"), fontsize=FS, pad=2)
    axn.axis("off")
    axn.margins(0.15)

fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=GCOL[g], mec="black", mew=0.4, ms=4, label=g)
                    for g in GROUPS] +
           [Line2D([], [], marker=m, ls="", mfc="white", mec="black", mew=0.4, ms=4, label=t)
            for m, t in (("^", "up vs control"), ("v", "down vs control"), ("o", "unchanged"))] +
           [Line2D([], [], color=PAL["malted"], lw=1.2, label="joins two malting-only features")],
           loc="lower left", bbox_to_anchor=(68 / W, 1 / H), ncol=4, frameon=False, handletextpad=0.3,
           columnspacing=1.0, labelspacing=0.3)

OUT.mkdir(exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=500)
print("wrote", OUT / f"{STEM}.pdf")
