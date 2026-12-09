"""Figure 4: molecular network by NPClassifier pathway, with pie-chart tiles for four compound families."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Wedge
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
MM = 1 / 25.4
W, H = 190, 231
FS, FS_TICK, FS_SMALL, FS_PANEL = 7, 6, 6, 8
FS_NET = 8
TREATMENTS = ["control", "dehulled", "malted"]
R_MIN, R_MAX = 1.1, 2.3
PATHWAY = {"Fatty acids": "#3b6fb6", "Terpenoids": "#8e5aa8", "Shikimates and Phenylpropanoids": "#e0a526",
           "Amino acids and Peptides": "#2a9d9a", "Carbohydrates": "#d36f9a", "Alkaloids": "#1b4f5c",
           "Polyketides": "#c9a0dc", "unclassified": "#d4d4d4"}
FAMILY = {17: "fatty acyls,\nglycerolipids", 12: "triterpene\naglycones", 36: "soyasaponins (b)",
          10: "flavonoid\nglycosides (e)", 1: "lyso-PEs", 43: "diterpenoids (c)",
          24: "lyso-PCs", 45: "PCs", 13: "PIs",
          2: "flavan-3-ols", 52: "prenyl\nflavonoids (d)", 134: "dihydro-\nflavonols", 8: "daidzein (d)",
          135: "procyanidins", 53: "purine\nnucleosides", 75: "peptides"}
CONTAMINANT = [31]
LINE_H, CHAR_W = 3.07, 1.49
NAME_DX = {1389: 3}
TILES = [
    ("b", [36], "soyasaponins", (3, 66, 108, 79),
     {2408: "dehydrosoyasaponin I", 2283: "soyasaponin I"}, [2283, 2408]),
    ("c", [43], "diterpenoids", (114, 66, 73, 79),
     {1389: "kaurane diacid", 1469: "tetrahydroxy-ent-kauranoic acid"}, [1389, 1469]),
    ("d", [[8, 52], [181, 92, 299, 284]], "daidzein and prenylated flavonoids", (3, 3, 70, 60),
     {1498: ("daidzein", 105), 2001: ("abyssinone II", 75), 2057: ("3'-prenyldaidzein", 90), 1570: ("fellavine", 70),
      1899: ("5-deoxykievitone", 115), 2115: ("pyranocoumarin", 270)},
     [2057]),
    ("e", [10], "flavonoid glycosides", (76, 3, 68, 60),
     {858: ("daidzin", 80), 761: ("daidzein diglucoside", 145), 1314: ("genistin", 255), 1154: ("rutin", 290),
      179: ("raffinose", 215), 1200: ("daidzein hexoside", 30)},
     []),
]

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

nodes = pd.read_parquet(P / "network/nodes.parquet")
edges = pd.read_parquet(P / "network/edges.parquet")
table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
ann = pd.read_parquet(P / "annotations/merged.parquet")
raw = pd.read_parquet(P / "features/feature_table_raw.parquet")
meta = pd.read_parquet(P / "features/metadata.parquet")
hc = table.high_confidence.fillna(False).astype(bool)
isf = table.isf_confident.fillna(False).astype(bool)
pathway = table.npc_pathway.str.split("|").str[0].fillna("unclassified")
RB = meta.group.str.startswith(("red_", "brown_"))
means = pd.DataFrame({t: raw[list(meta.index[(meta.treatment == t) & RB])].fillna(0).mean(axis=1) for t in TREATMENTS})
size = np.log10(means.max(axis=1).clip(lower=1))
size = (size - size.min()) / (size.max() - size.min())


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


def family_graph(comp):
    members = nodes.index[nodes.component_id == comp]
    g = nx.Graph()
    g.add_nodes_from(members)
    e = edges[edges.feature_id_1.isin(members) & edges.feature_id_2.isin(members)]
    g.add_edges_from(e[["feature_id_1", "feature_id_2"]].itertuples(index=False))
    return g


def unit_layout(g):
    """Kamada-Kawai, long axis horizontal, scaled so the longer side is 1."""
    lay = nx.kamada_kawai_layout(g) if len(g) > 2 else nx.spring_layout(g, seed=1)
    xy = np.array([lay[n] for n in g])
    xy = xy - xy.mean(0)
    if len(xy) > 2:
        _, _, vt = np.linalg.svd(xy, full_matrices=False)
        xy = xy @ vt.T
    xy = xy - xy.min(0)
    xy = xy / max(np.ptp(xy, 0).max(), 1e-9)
    return dict(zip(g, xy))


def panel_a(ax, aw, ah):
    """All families, largest first, shelf-packed into aw x ah mm; cell side ~ sqrt(size)."""
    comps = nodes.groupby("component_id").size().sort_values(ascending=False)
    comps = comps[(comps >= 3) & ~comps.index.isin(CONTAMINANT)]
    gap = 0.5
    graphs = {c: family_graph(c) for c in comps.index}
    lays = {c: unit_layout(g) for c, g in graphs.items()}
    ratio = {c: max(max(p[1] for p in lay.values()), 0.15) for c, lay in lays.items()}
    for k in np.arange(4.0, 0.5, -0.05):
        x, y, row_h, cells = 0.0, ah, 0.0, []
        for comp, n in comps.items():
            s = max(k * np.sqrt(n), 2.2)
            label = FAMILY.get(comp, "").split("\n")
            h = s * ratio[comp] + (0.5 + LINE_H * len(label) if comp in FAMILY else 0)
            s = max(s, CHAR_W * max(map(len, label)))
            if x + s > aw:
                x, y, row_h = 0.0, y - row_h - gap, 0.0
            cells.append((x, y, s))
            x, row_h = x + s + gap, max(row_h, h)
        if y - row_h >= 0:
            break
    for comp, (x0, top, s) in zip(comps.index, cells):
        g, d = graphs[comp], max(k * np.sqrt(len(graphs[comp])), 2.2) - 0.8
        y0 = top - 0.4 - ratio[comp] * d
        dx = (s - 0.8 - d) / 2
        pos = {n: (x0 + 0.4 + dx + p[0] * d, y0 + p[1] * d) for n, p in lays[comp].items()}
        if comp in FAMILY:
            ax.text(x0 + s / 2, y0 - 0.5, FAMILY[comp], fontsize=FS_NET, ha="center", va="top", linespacing=1.0)
        for a, b in g.edges:
            ax.plot(*zip(pos[a], pos[b]), color="#b5b5b5", lw=0.25, zorder=1)
        for big in (False, True):
            f = [n for n in g if hc[n] == big]
            ax.scatter([pos[n][0] for n in f], [pos[n][1] for n in f], s=8 if big else 4,
                       c=[PATHWAY[pathway[n]] for n in f], edgecolors="black" if big else "none",
                       linewidths=0.3, zorder=3 if big else 2)
    ax.set_xlim(0, aw)
    ax.set_ylim(0, ah)
    ax.set_aspect("equal")
    ax.axis("off")


MAX_EDGE = 11


def without_isf(comp):
    """The family with its in-source fragments merged into their parent (the fragment's edges move to the parent, keeping the higher cosine), so no path is lost."""
    members = set(nodes.index[nodes.component_id == comp])
    e = edges[edges.feature_id_1.isin(members) & edges.feature_id_2.isin(members)]
    g = nx.Graph()
    g.add_nodes_from(members)
    for a, b, cos in e[["feature_id_1", "feature_id_2", "cosine"]].itertuples(index=False):
        g.add_edge(a, b, cosine=cos)
    for f in [f for f in members if isf.get(f, False)]:
        parent = table.isf_parent.get(f)
        nbrs = [(n, g[f][n]["cosine"]) for n in g[f]]
        g.remove_node(f)
        if pd.notna(parent) and int(parent) in g:
            targets = [(n, c) for n, c in nbrs if n != int(parent)]
            hub = int(parent)
        elif len(nbrs) > 1 and nx.number_connected_components(g) > 1:
            hub, targets = nbrs[0][0], nbrs[1:]
        else:
            continue
        for n, cos in targets:
            if not g.has_edge(hub, n) or g[hub][n]["cosine"] < cos:
                g.add_edge(hub, n, cosine=cos)
    return g


def separate(xy, r, lo, hi, gap=0.3, steps=400):
    """Push apart pies that overlap (centres closer than r_i + r_j + gap mm), half each way, kept inside lo-hi."""
    xy = xy.copy()
    for _ in range(steps):
        d = xy[:, None, :] - xy[None, :, :]
        dist = np.linalg.norm(d, axis=2) + np.eye(len(xy))
        need = r[:, None] + r[None, :] + gap - dist
        np.fill_diagonal(need, 0)
        if (need <= 1e-3).all():
            break
        push = np.where(need > 0, need / 2 / dist, 0)[:, :, None] * d
        xy = np.clip(xy + push.sum(axis=1), np.array(lo) + r[:, None], np.array(hi) - r[:, None])
    return xy


def family_layout(comps, w, h):
    """Node positions in mm inside a w x h box."""
    if isinstance(comps[0], list):
        pos, e, rh = {}, [], h / len(comps)
        for k, row in enumerate(comps):
            p, ee = family_layout(row, w, rh)
            pos.update({f: xy + [0, (len(comps) - 1 - k) * rh] for f, xy in p.items()})
            e += ee
        return pos, e
    pos, pad, graphs = {}, R_MAX + 1, []
    cell = w / len(comps)
    for i, comp in enumerate(comps):
        g = without_isf(comp)
        graphs.append(g)
        lay = nx.kamada_kawai_layout(g)
        xy = np.array([lay[n] for n in g])
        xy = xy - xy.mean(0)
        if len(xy) > 2:
            _, _, vt = np.linalg.svd(xy, full_matrices=False)
            xy = xy @ vt.T
        span = np.maximum(np.ptp(xy, 0), 1e-9)
        lengths = [np.linalg.norm(lay[a] - lay[b]) for a, b in g.edges]
        scale = min((cell - 2 * pad) / span[0], (h - 2 * pad) / span[1], MAX_EDGE / np.median(lengths))
        xy = (xy - xy.min(0) - span / 2) * scale + [i * cell + cell / 2, h / 2]
        xy = separate(xy, np.array([R_MIN + (R_MAX - R_MIN) * size[n] for n in g]),
                      (i * cell + pad, pad), ((i + 1) * cell - pad, h - pad))
        pos.update(zip(g, xy))
    e = [(a, b, d["cosine"]) for g in graphs for a, b, d in g.edges(data=True)]
    return pos, e


def pie(ax, xy, f, r):
    share = means.loc[f] / means.loc[f].sum() if means.loc[f].sum() > 0 else pd.Series(1 / 3, index=TREATMENTS)
    start = 90.0
    for t in TREATMENTS:
        if share[t] > 0:
            ax.add_patch(Wedge(xy, r, start, start + 360 * share[t], facecolor=PAL[t], edgecolor="none", zorder=3))
            start += 360 * share[t]
    ax.add_patch(Circle(xy, r, fill=False, lw=0.6 if hc.get(f, False) else 0.3,
                        edgecolor="black" if hc.get(f, False) else "#8a8a8a", zorder=4))


STRIP_H = 19
BOND_MM = 1.3
SIDE: set = set()
SIDE_W = 30
VECTOR_DPI = 1000


def structure(ax, fid, x, y, w, h):
    """The compound's skeleton in the (x, y, w, h) mm box of ``ax``."""
    mol = Chem.MolFromSmiles(ann.smiles[fid])
    Chem.RemoveStereochemistry(mol)
    dr = rdMolDraw2D.MolDraw2DCairo(round(w * MM * VECTOR_DPI), round(h * MM * VECTOR_DPI))
    dr.drawOptions().clearBackground = False
    dr.drawOptions().bondLineWidth = 2
    dr.drawOptions().padding = 0.02
    dr.drawOptions().useBWAtomPalette()
    dr.drawOptions().fixedBondLength = BOND_MM * MM * VECTOR_DPI
    dr.drawOptions().minFontSize = 36
    rdMolDraw2D.PrepareAndDrawMolecule(dr, mol)
    dr.FinishDrawing()
    inset = ax.inset_axes([x, y, w, h], transform=ax.transData)
    inset.imshow(plt.imread(io.BytesIO(dr.GetDrawingText()), format="png"))
    inset.axis("off")


def tile(fig, letter, comps, title, box, labels, structs):
    x, y, w, h = box
    fig.patches.append(FancyBboxPatch((x / W, y / H), w / W, h / H, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor="#f5f5f4", edgecolor="none", zorder=-1))
    fig.text((x + 2) / W, (y + h - 1.5) / H, letter, fontsize=FS_PANEL, fontweight="bold", va="top")
    flat = [c for r in comps for c in r] if isinstance(comps[0], list) else comps
    n = int((nodes.component_id.isin(flat) & ~isf.reindex(nodes.index).fillna(False)).sum())
    fig.text((x + 6) / W, (y + h - 1.8) / H, f"{title}  ", fontsize=FS, va="top")
    fig.text((x + w - 2) / W, (y + h - 1.8) / H, f"{n} features", fontsize=FS_SMALL, va="top", ha="right",
             color="#6b6b6b")
    aw, ah = w - 4, h - 9
    ax = fig.add_axes(rect(x + 2, y + 1, aw, ah))
    ax.set_xlim(0, aw)
    ax.set_ylim(0, ah)
    ax.set_aspect("equal")
    ax.axis("off")
    side = letter in SIDE and len(structs) == 2
    base = STRIP_H if structs and not side else 0
    left = SIDE_W if side else 0
    pos, e = family_layout(comps, aw - 2 * left, ah - base)
    pos = {f: p + [left, base] for f, p in pos.items()}
    for a, b, cos in e:
        ax.plot(*zip(pos[a], pos[b]), color="#a3a3a3", lw=0.3 + 1.6 * (cos - 0.7) / 0.3, zorder=1,
                solid_capstyle="round")
    for f, p in pos.items():
        pie(ax, p, f, R_MIN + (R_MAX - R_MIN) * size[f])
    callouts(ax, pos, {f: v for f, v in labels.items() if f not in structs}, aw, ah, base)
    structs = sorted(structs, key=lambda f: pos[f][0])
    cell = aw / max(len(structs), 1)
    for i, f in enumerate(structs):
        name = labels[f][0] if isinstance(labels[f], tuple) else labels[f]
        if side:
            bx, by, bw, bh = (1 if i == 0 else aw - SIDE_W + 1), ah / 2 - 9, SIDE_W - 2, 22
            structure(ax, f, bx, by, bw, bh)
            ax.text(bx + bw / 2, by - 0.5, name, fontsize=FS_NET, ha="center", va="top")
            top = np.array([bx + bw if i == 0 else bx, by + bh / 2])
        else:
            bw = min(cell, 32) - 2
            cx = np.clip(pos[f][0], bw / 2 + 1, aw - bw / 2 - 1) if len(structs) == 1 else (i + 0.5) * cell
            structure(ax, f, cx - bw / 2, 3, bw, STRIP_H - 3.5)
            nx_ = cx + NAME_DX.get(f, 0)
            t = ax.text(nx_, 0.3, name, fontsize=FS_NET, ha="center", va="bottom")
            bb = t.get_window_extent().transformed(ax.transData.inverted())
            t.set_x(nx_ + max(0, 1 - bb.x0) - max(0, bb.x1 - (aw - 1)))
            top = np.array([cx, STRIP_H - 0.3])
        d = top - pos[f]
        rim = pos[f] + d / np.linalg.norm(d) * (R_MIN + (R_MAX - R_MIN) * size[f])
        ax.plot(*zip(rim, top), color="black", lw=0.4, zorder=5)


def callouts(ax, pos, labels, aw, ah, y_min=0, sep=np.radians(28), out=2.5):
    """Labels outside their family, on the ray from the family centre through the node (rays spread to >= ``sep`` apart, or a fixed angle given with the name), with a leader line; kept inside the aw x ah mm axes, above ``y_min``."""
    fixed = {f: np.radians(v[1]) for f, v in labels.items() if isinstance(v, tuple)}
    labels = {f: v[0] if isinstance(v, tuple) else v for f, v in labels.items()}
    by_comp = {}
    for f in labels:
        by_comp.setdefault(nodes.component_id[f], []).append(f)
    for comp, fs in by_comp.items():
        xy = np.array([p for n, p in pos.items() if nodes.component_id[n] == comp])
        c = xy.mean(0)
        radius = np.linalg.norm(xy - c, axis=1).max() + out
        fs = sorted(fs, key=lambda f: np.arctan2(*(pos[f] - c)[::-1]))
        ang = np.array([np.arctan2(*(pos[f] - c)[::-1]) for f in fs])
        for _ in range(50):
            for i in range(len(ang)):
                j = (i + 1) % len(ang)
                gap = (ang[j] - ang[i]) % (2 * np.pi) if len(ang) > 1 else 2 * np.pi
                if gap < sep:
                    ang[i] -= (sep - gap) / 2
                    ang[j] += (sep - gap) / 2
        for f, a in zip(fs, ang):
            a = fixed.get(f, a)
            u = np.array([np.cos(a), np.sin(a)])
            ha = "left" if u[0] > 0.35 else "right" if u[0] < -0.35 else "center"
            tw = CHAR_W * len(labels[f])
            lo = {"left": 1, "right": 1 + tw, "center": 1 + tw / 2}[ha]
            hi = {"left": aw - 1 - tw, "right": aw - 1, "center": aw - 1 - tw / 2}[ha]
            xt = np.clip(c + u * radius, [lo, y_min + 1.5], [hi, ah - 1.5])
            va = "bottom" if u[1] > 0.35 else "top" if u[1] < -0.35 else "center"
            ax.annotate(labels[f], pos[f], xytext=xt, textcoords="data", fontsize=FS_NET, ha=ha, va=va,
                        zorder=5, arrowprops=dict(arrowstyle="-", lw=0.4, color="black", shrinkA=0, shrinkB=2.5))


def legend(fig, x, y):
    """Pie key and encodings, drawn in mm at the bottom right."""
    ax = fig.add_axes(rect(x, y, 43, 50))
    ax.set_xlim(0, 43)
    ax.set_ylim(0, 50)
    ax.set_aspect("equal")
    ax.axis("off")
    start = 90
    for t, share in zip(TREATMENTS, (0.5, 0.25, 0.25)):
        ax.add_patch(Wedge((7, 38), 5, start, start + 360 * share, facecolor=PAL[t], edgecolor="none"))
        start += 360 * share
    ax.add_patch(Circle((7, 38), 5, fill=False, lw=0.3, edgecolor="#8a8a8a"))
    for i, t in enumerate(TREATMENTS):
        ax.add_patch(plt.Rectangle((15, 40.5 - 4 * i), 2.6, 2.6, facecolor=PAL[t]))
        ax.text(19, 41.8 - 4 * i, t, fontsize=FS_SMALL, va="center")
    ax.text(1, 48.5, "b-e: mean abundance", fontsize=FS_SMALL, va="center")
    ax.add_patch(Circle((7, 22), 2, facecolor=PAL["control"], edgecolor="black", lw=0.6))
    ax.text(12, 22, "high-confidence", fontsize=FS_SMALL, va="center")
    for i, (lw, text) in enumerate([(0.3, "cosine 0.7"), (1.9, "cosine 1.0")]):
        ax.plot([3, 11], [7 - 4 * i, 7 - 4 * i], color="#a3a3a3", lw=lw, solid_capstyle="round")
        ax.text(12, 7 - 4 * i, text, fontsize=FS_SMALL, va="center")


fig = plt.figure(figsize=(W * MM, H * MM))
panel_a(fig.add_axes(rect(3, 157, 184, 70)), 184, 70)
fig.legend(handles=[Patch(facecolor=c, label=t.lower().replace("shikimates and phenylpropanoids",
                                                              "shikimates / phenylpropanoids"))
                    for t, c in PATHWAY.items()]
           + [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", mew=0.4, ms=3.5,
                         label="high-confidence annotation")],
           title="a: NPClassifier pathway", loc="upper left", bbox_to_anchor=(4 / W, 156 / H), frameon=False,
           ncol=5, fontsize=FS_SMALL,
           title_fontsize=FS_SMALL, handlelength=1.2, handleheight=0.9, alignment="left", columnspacing=1.2)
for letter, comps, title, box, labels, structs in TILES:
    tile(fig, letter, comps, title, box, labels, structs)
legend(fig, 146, 4)
for x, y, letter in [(3, 229, "a")]:
    fig.text(x / W, y / H, letter, fontsize=FS_PANEL, fontweight="bold", va="top")
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig4_network.{ext}", dpi=500 if ext == "png" else VECTOR_DPI)
print("wrote", OUT / "fig4_network.pdf", f"| {W} × {H} mm")
