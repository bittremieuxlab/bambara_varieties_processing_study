"""Figure S5: flavonoid conjugates under dehulling and malting."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
TAB = ROOT / "output" / "tables"
OUT = ROOT / "output" / "figures"
MM = 1 / 25.4
W, H = 190, 104
FS, FS_SMALL, FS_PANEL = 7, 6, 8
Q, FC, NEW_FRAC, VMAX = 0.05, 1.0, 0.01, 6

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def rect(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


ISO = {"daidzein", "genistein", "formononetin", "calycosin", "dihydrodaidzein", "equol", "coumestrol"}
FLAVONOL = {"quercetin", "kaempferol", "myricetin", "isorhamnetin"}
TYPES = {"free aglycone": "#2a78d6", "glycoside": "#1baf7a", "malonyl glycoside": "#eda100",
         "prenylated": "#eb6834", "oligomer": "#e87ba4"}
MARKERS = {"free aglycone": "o", "glycoside": "s", "malonyl glycoside": "D", "prenylated": "^", "oligomer": "P"}

d = pd.read_csv(TAB / "figure4_aglycone_patterns.csv", index_col=0)
d = d[d.excluded.isna()].copy()
nodes = pd.read_parquet(P / "network/nodes.parquet")
edges = pd.read_parquet(P / "network/edges.parquet")
S = {v: pd.read_parquet(P / "stats" / f"{v}_malted_vs_dehulled.parquet") for v in ["red", "brown"]}
raw = pd.read_parquet(P / "features/feature_table_raw.parquet").fillna(0)
grp = pd.read_parquet(P / "features/metadata.parquet").group.reindex(raw.columns)
ctl = raw.loc[:, grp.isin(["red_control", "brown_control"]).values].max(axis=1)
proc = raw.loc[:, grp.isin(["red_dehulled", "red_malted", "brown_dehulled", "brown_malted"]).values].mean(axis=1)
NEW = set(raw.index[ctl < NEW_FRAC * proc])
prenyl = set(pd.read_csv(TAB / "figure4_prenyl_products.csv", index_col=0).index)
prenyl |= set(d.index[d.conjugate.astype(str).str.contains("prenyl")])


def ctype(r):
    c = str(r.conjugate)
    if r.form == "free aglycone" or c in ("O-methyl", "hydroxy", "nan"):
        return "free aglycone"
    if "prenyl" in c:
        return "prenylated"
    if "oligomer" in c or c == "other":
        return "oligomer"
    if "malonyl" in c:
        return "malonyl glycoside"
    return "glycoside"


d["type"] = d.apply(ctype, axis=1)
d["dx"] = d[["log2fc_red_dehulled_vs_control", "log2fc_brown_dehulled_vs_control"]].mean(axis=1)
d["my"] = d[["log2fc_red_malted_vs_control", "log2fc_brown_malted_vs_control"]].mean(axis=1)

TX, TY, TW, TH = 88, 3, 100, 96
UNLINKED = [2094, 2322]
PANELS = {10: ("glycosides (10)", [0.00, 0.40, 0.48, 0.56]),
          52: ("prenyl flavonoids (52)", [0.50, 0.66, 0.50, 0.28]),
          181: ("prenyldaidzein (181)", [0.50, 0.45, 0.25, 0.19]),
          92: ("kievitone type (92)", [0.75, 0.45, 0.25, 0.19]),
          299: ("fellavine (299)", [0.50, 0.25, 0.25, 0.18]),
          284: ("pyranocoumarins (284)", [0.75, 0.25, 0.25, 0.18]),
          8: ("daidzein (8)", [0.50, 0.04, 0.25, 0.19]),
          "u": ("not linked", [0.75, 0.04, 0.25, 0.19])}
LABELS = {858: ("daidzin", (-22, 3)), 1314: ("genistin", (4, 3)), 761: ("daidzein diglucoside", (-30, 6)),
          1154: ("rutin", (-12, -7)), 2001: ("abyssinone II", (4, -6)), 1740: ("prenyl malonyldaidzin", (4, 2)),
          2057: ("3'-prenyldaidzein", (5, -7)), 1899: ("5-deoxykievitone", (-20, 6)),
          1570: ("fellavine", (-10, -9)), 1498: ("daidzein", (4, 2)),
          2094: ("corylin", (-12, -9)), 2322: ("psoralidin", (-10, 5))}
fam_order = [f for f in PANELS if f != "u"]
LINKED = d[d.index.isin(nodes.index[nodes.component_id.isin(fam_order)]) | d.index.isin(UNLINKED)].copy()
LINKED["o"] = nodes.component_id.reindex(LINKED.index).map({c: i for i, c in enumerate(fam_order)}).fillna(len(fam_order))
NUM = {f: i for i, f in enumerate(LINKED.sort_values(["o", "rt"]).index, start=1)}
NUM_OFF = {2001: (-11, -2), 2057: (2, -7), 1454: (-3, -8), 1375: (3, -5), 1386: (-10, 1), 1740: (-10, 2),
           858: (-6, 3)}
NUM_AT = {761: (-2.2, 6.6), 1200: (-2.2, 5.3), 1046: (-2.2, 4.0), 1498: (-2.2, 2.7), 870: (-2.2, 1.4),
          745: (4.8, 0.7), 1203: (4.8, -0.4), 975: (4.8, -1.5), 769: (0.8, -5.8), 1069: (-2.2, 0.1)}

fig = plt.figure(figsize=(W * MM, H * MM))

bx = fig.add_axes(rect(14, 32, 62, 62))
lim = np.ceil(np.nanmax(np.abs(np.r_[d.dx, d.my]))) + 0.5
bx.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.5, ls="--", zorder=0)
bx.axhline(0, color="0.85", lw=0.4, zorder=0)
bx.axvline(0, color="0.85", lw=0.4, zorder=0)
for t in TYPES:
    s = d.type == t
    bx.scatter(d.dx[s], d.my[s], s=12, c=TYPES[t], marker=MARKERS[t], edgecolors="white", linewidths=0.3,
               label=f"{t} ({s.sum()})", zorder=2)
    s = s & d.index.isin(list(NUM))
    bx.scatter(d.dx[s], d.my[s], s=12, c=TYPES[t], marker=MARKERS[t], edgecolors="black", linewidths=0.5, zorder=3)
for f, i in NUM.items():
    if f in NUM_AT:
        bx.annotate(str(i), (d.dx[f], d.my[f]), xytext=NUM_AT[f], textcoords="data", fontsize=FS_SMALL - 1,
                    ha="right" if NUM_AT[f][0] < d.dx[f] else "left", va="center", zorder=4,
                    arrowprops=dict(arrowstyle="-", lw=0.3, color="0.3", shrinkA=0.5, shrinkB=1.5))
    else:
        bx.annotate(str(i), (d.dx[f], d.my[f]), xytext=NUM_OFF.get(f, (2.5, 1.5)), textcoords="offset points",
                    fontsize=FS_SMALL - 1, zorder=4)
bx.set_xlim(-lim, lim)
bx.set_ylim(-lim, lim)
bx.set_aspect("equal")
bx.set_xlabel("dehulled vs control, log2FC")
bx.set_ylabel("malted vs control, log2FC")
bx.text(-lim + 0.5, lim - 0.5, "larger on\nmalting", fontsize=FS_SMALL, color="0.4", va="top")
bx.text(lim - 0.5, -lim + 0.5, "larger on\ndehulling", fontsize=FS_SMALL, color="0.4", ha="right")
for sp in ["top", "right"]:
    bx.spines[sp].set_visible(False)
bx.legend(title="conjugate type", frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2,
          title_fontsize=FS_SMALL, handletextpad=0.2, borderaxespad=0, columnspacing=1.0, alignment="left")
fig.text(2 / W, (H - 2) / H, "a", fontsize=FS_PANEL, fontweight="bold", va="top")

NET_OFF = {1046: (-6, -14), 1203: (-2, 5), 1200: (4, 2), 1069: (-11, -6)}
CMAP = plt.get_cmap("PuOr_r")


def mvd(f):
    x = np.mean([S[v].log2fc[f] for v in S])
    s = [np.sign(S[v].log2fc[f]) if S[v].p_adj[f] < Q and abs(S[v].log2fc[f]) > FC else 0 for v in S]
    return x, int(sum(s))


drawn = []
for fam, (title, (fx, fy, fw, fh)) in PANELS.items():
    ax = fig.add_axes(rect(TX + fx * TW, TY + fy * TH, fw * TW, fh * TH))
    g = nx.Graph()
    if fam == "u":
        g.add_nodes_from(UNLINKED)
    else:
        g.add_nodes_from(nodes.index[nodes.component_id == fam])
        g.add_edges_from(edges[edges.component_id == fam][["feature_id_1", "feature_id_2"]].itertuples(index=False))
    small = len(g) <= 2
    pos = ({f: np.array([x, 0.0]) for f, x in zip(sorted(g), [-0.6, 0.6])} if small
           else nx.kamada_kawai_layout(g))
    for u, v in g.edges:
        ax.plot(*zip(pos[u], pos[v]), color="0.8", lw=0.35, zorder=1)
    for f in g:
        m = (None if f not in d.index and f not in prenyl else "^" if f in prenyl else "s" if d.core[f] in ISO
             else "o" if d.core[f] in FLAVONOL else "D")
        if m is None or f not in S["red"].index:
            ax.plot(*pos[f], marker="o", ms=1.5, color="0.65", ls="", zorder=2)
            continue
        x, call = mvd(f)
        drawn.append(dict(feature=f, family=fam, shape=m, mvd=x, call=call, new=f in NEW))
        ax.plot(*pos[f], marker=m, ms=4.6 if m != "^" else 5.2, ls="", zorder=3,
                mfc=CMAP((np.clip(x, -VMAX, VMAX) + VMAX) / (2 * VMAX)),
                mec="black" if abs(call) == 2 else "0.55", mew=0.8 if abs(call) == 2 else 0.3)
        if f in NEW:
            ax.annotate("*", pos[f], xytext=(-6, 0.5), textcoords="offset points", fontsize=8, fontweight="bold",
                        ha="center", va="center", zorder=5)
        if f in LABELS:
            txt = f"{NUM[f]} {LABELS[f][0]}" if f in NUM else LABELS[f][0]
            ax.annotate(txt, pos[f], xytext=LABELS[f][1], textcoords="offset points", fontsize=FS_SMALL, zorder=4)
        elif f in NUM:
            ax.annotate(str(NUM[f]), pos[f], xytext=NET_OFF.get(f, (3, 2)), textcoords="offset points",
                        fontsize=FS_SMALL - 1, zorder=4,
                        arrowprops=dict(arrowstyle="-", lw=0.3, shrinkA=0, shrinkB=2) if f == 1046 else None)
    ax.set_title(title, fontsize=FS_SMALL, loc="left", fontweight="bold", pad=1)
    ax.set_aspect("equal")
    ax.set_anchor("N")                                 # top-aligned: titles in a row line up, no band above
    ax.margins(0.25 if fam != 10 else 0.06)
    if small:
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-0.9, 0.9)
    ax.axis("off")
h = [Line2D([], [], ls="", marker=m, ms=4.5, mfc="0.85", mec="0.55", mew=0.3, label=l)
     for m, l in [("s", "isoflavonoid"), ("o", "flavonol"), ("D", "aurone"), ("^", "prenylated")]]
h += [Line2D([], [], ls="", marker="o", ms=4.5, mfc="0.85", mec="black", mew=0.8, label="differs in both varieties"),
      Line2D([], [], ls="", marker="$*$", ms=4.5, color="black", label="absent or trace in control")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(TX / W, (TY + 23) / H), ncol=2, frameon=False,
           handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
cax = fig.add_axes(rect(TX + 4, TY + 30, 36, 1.6))
cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-VMAX, VMAX), CMAP), cax=cax, orientation="horizontal")
cb.set_label("malted − dehulled, log2FC", fontsize=FS_SMALL, labelpad=1)
cb.ax.tick_params(labelsize=FS_SMALL, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
fig.text(84 / W, (H - 2) / H, "b", fontsize=FS_PANEL, fontweight="bold", va="top")

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"figS5_flavonoid_conjugates.{ext}", dpi=500)
print("wrote", OUT / "figS5_flavonoid_conjugates.pdf", f"| {W} x {H} mm")

print(f"\na: {len(d)} compounds;", d.type.value_counts().to_dict())
print("median log2FC (mean of red, brown) by conjugate type:")
print(d.groupby("type")[["dx", "my"]].median().round(1).to_string())
c = pd.DataFrame(drawn)
c["group"] = c["shape"].map({"^": "prenylated", "s": "isoflavonoid", "o": "flavonol", "D": "aurone"})
print("\nb: marked nodes by group: calls (-2 = higher in dehulled, 2 = higher in malt, else not both varieties), "
      "absent / trace in control")
print(c.groupby("group").agg(n=("feature", "size"), dehull=("call", lambda x: (x == -2).sum()),
                             malt=("call", lambda x: (x == 2).sum()), new=("new", "sum")).to_string())
print("prenylated higher in malt:", c[(c.group == "prenylated") & (c.call == 2)].feature.tolist(),
      "| higher in dehulled:", c[(c.group == "prenylated") & (c.call == -2)].feature.tolist())
