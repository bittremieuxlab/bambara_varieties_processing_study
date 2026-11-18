"""Figure 2: chemical classes changed by dehulling, malting and variety, flavonoid heatmap and compound box plots."""
from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Wedge
from matplotlib.path import Path as MPath
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
Q, FC = 0.05, 1.0
STACKED = "--stacked" in sys.argv
STEM = "fig2_chemical_classes_stacked" if STACKED else "fig2_chemical_classes"
VECTOR_DPI = 1000
MM = 1 / 25.4
W, H = 190, 140
FS, FS_SMALL, FS_PANEL = 7, 6, 8

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

ann = pd.read_parquet(P / "annotations" / "merged.parquet")
fg = pd.read_csv(P / "analysis" / "feature_groups.tsv", sep="\t")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
reps = set(fg.loc[fg.representative, "feature_id"])
d = ann[ann.index.isin(reps) & ann.index.isin(X.index) & ann.npc_pathway.notna()][["npc_pathway", "npc_superclass", "npc_class"]]
d = d.apply(lambda c: c.str.split("|").str[0])


def call(treatment, varieties):
    """+1 / -1 if significant in the same direction in a majority of varieties, else 0."""
    sig = pd.concat([np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0)
                     for s in (pd.read_parquet(P / "stats" / f"{v}_{treatment}_vs_control.parquet").reindex(d.index)
                               for v in varieties)], axis=1)
    m = sig.mean(axis=1)
    return np.sign(m).where(m.abs() > 0.5, 0)


def any_variety(treatment, varieties):
    """+1 / -1 if significant in >= 1 variety and none the other way; 9 if varieties disagree; else 0."""
    sig = pd.concat([np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0)
                     for s in (pd.read_parquet(P / "stats" / f"{v}_{treatment}_vs_control.parquet").reindex(d.index)
                               for v in varieties)], axis=1)
    up, down = (sig == 1).any(axis=1), (sig == -1).any(axis=1)
    return pd.Series(np.where(up & down, 9, np.where(up, 1, np.where(down, -1, 0))), index=d.index)


d["D"] = call("dehulled", ["red", "brown"])
d["M"] = call("malted", ["red", "cream", "brown"])
changed = (d.D != 0) | (d.M != 0)
d["D"] = d.D.where((d.D != 0) | ~changed, any_variety("dehulled", ["red", "brown"]))
d["M"] = d.M.where((d.M != 0) | ~changed, any_variety("malted", ["red", "cream", "brown"]))
RESPONSE = {(1, 1): "malting and dehulling, up", (-1, -1): "malting and dehulling, down", (0, 1): "malting only, up", (0, -1): "malting only, down",
            (1, 0): "dehulling only, up", (-1, 0): "dehulling only, down", (1, -1): "opposite", (-1, 1): "opposite"}
d["response"] = ["mixed" if 9 in (a, b) else RESPONSE.get((a, b), "unchanged") for a, b in zip(d.D, d.M)]

VARIETIES = ["red", "cream", "brown"]
above, lfc = {}, {}
for a, b in [("red", "cream"), ("red", "brown"), ("cream", "brown")]:
    s = pd.read_parquet(P / "stats" / f"control_{a}_vs_{b}.parquet").reindex(d.index)
    sig = np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0)
    above[b, a], above[a, b] = sig, -sig
    lfc[b, a], lfc[a, b] = s.log2fc, -s.log2fc
PAIR = {"red": "cream + brown", "cream": "red + brown", "brown": "red + cream"}
top, bottom = pd.Series(None, index=d.index, dtype=object), pd.Series(None, index=d.index, dtype=object)
for v in VARIETIES:
    x, y = (above[v, o] for o in VARIETIES if o != v)
    top[(x == 1) & (y == 1)] = v
    bottom[(x == -1) & (y == -1)] = v
d["variety"] = "unchanged"
d.loc[top.notna(), "variety"] = top.dropna() + " only"
d.loc[bottom.notna(), "variety"] = bottom.dropna().map(PAIR)
graded = top.notna() & bottom.notna()
for i in graded[graded].index:
    t, b = top[i], bottom[i]
    m = next(v for v in VARIETIES if v not in (t, b))
    d.at[i, "variety"] = f"{t} only" if lfc[t, m][i] > lfc[m, b][i] else PAIR[b]

EARLY = "Chalcones, flavanones,\nflavones, aurones"
FLAV = {"Chalcones": EARLY, "Flavanones": EARLY, "Aurones": EARLY, "Flavones": EARLY, "Flavonols": "Flavonols",
        "Flavan-3-ols": "Flavan-3-ols &\nproanthocyanidins", "Proanthocyanins": "Flavan-3-ols &\nproanthocyanidins",
        "Anthocyanidins": "Anthocyanidins &\ndihydroflavonols", "Dihydroflavonols": "Anthocyanidins &\ndihydroflavonols"}
MIN_ARC = 8


def group(r):
    """Right-hand arc."""
    if r.npc_superclass == "Flavonoids":
        return FLAV.get(r.npc_class, "Other flavonoids")
    return r.npc_superclass


def table(col, rows):
    """Features x (left group `col`, right class arc), ordered so ribbons cross as little as possible."""
    ch = d[d[col].isin(rows) & d.npc_superclass.notna()].copy()
    ch["grp"] = ch.apply(group, axis=1)
    n_grp = ch.grp.value_counts()
    pooled = n_grp[n_grp < MIN_ARC].index.difference(list(FLAV.values()) + ["Other flavonoids"])
    ch.loc[ch.grp.isin(pooled), "grp"] = "Other superclasses"
    M = pd.crosstab(ch[col], ch.grp).reindex(rows).fillna(0).astype(int)
    pos = pd.Series(range(len(rows)), index=rows)
    order = (M.mul(pos, axis=0).sum() / M.sum()).sort_values().index.tolist()
    order.remove("Other superclasses"); order.append("Other superclasses")
    return M[order]


RESP = ["malting and dehulling, up", "malting only, up", "dehulling only, up", "dehulling only, down", "malting only, down", "malting and dehulling, down"]
_cm = plt.get_cmap("RdBu_r")
RCOL = {"malting and dehulling, up": _cm(0.95), "malting only, up": _cm(0.80), "dehulling only, up": _cm(0.67),
        "dehulling only, down": _cm(0.33), "malting only, down": _cm(0.20), "malting and dehulling, down": _cm(0.05)}
M = table("response", RESP)

VCOL = {"red": "#a42727", "cream": "#eece9e", "brown": "#48340f"}
VRESP = ["red only", "red + cream", "cream only", "cream + brown", "brown only", "red + brown"]
VARC = {r: [VCOL[v] for v in VARIETIES if v in r] for r in VRESP}
VRCOL = {r: tuple(np.mean([matplotlib.colors.to_rgb(c) for c in cs], axis=0)) for r, cs in VARC.items()}
MV = table("variety", VRESP)

GAP = np.radians(1.2)
R, RW = 1.0, 0.08
CHORD_H = 62 if STACKED else 50
XLIM, YLIM = 1.12, 1.24
LINE = 2.4 / (CHORD_H / (2 * YLIM))
COL_X = R + 0.24


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


def layout(sizes, start, end):
    """(start, end) angles of consecutive arcs from `start` clockwise to `end`, sized by `sizes`."""
    span = start - end - GAP * (len(sizes) - 1)
    out, a = [], start
    for s in sizes:
        w = span * s / sum(sizes)
        out.append((a, a - w))
        a -= w + GAP
    return out


def pt(a, r=R):
    return np.array([r * np.cos(a), r * np.sin(a)])


def arc_pts(a0, a1, r=R, n=30):
    return [pt(a, r) for a in np.linspace(a0, a1, n)]


def draw(ax, M, RCOL, ARC=None):
    """Chord diagram, left group (rows of `M`, coloured by `RCOL`; arcs by the colour list `ARC`, split radially if two) -> chemical class (columns of `M`)."""
    RESP, ORDER = M.index.tolist(), M.columns.tolist()
    ax.set_xlim(-XLIM, XLIM); ax.set_ylim(-YLIM, YLIM); ax.set_aspect("equal"); ax.axis("off")
    left = dict(zip(RESP, layout(M.sum(axis=1).tolist()[::-1], np.radians(260), np.radians(100))[::-1]))
    right = dict(zip(ORDER, layout(M.sum(axis=0).tolist(), np.radians(80), np.radians(-80))))

    lcur = {k: v[1] for k, v in left.items()}
    rcur = {k: v[0] for k, v in right.items()}
    codes = [MPath.MOVETO] + [MPath.LINETO] * 29 + [MPath.CURVE3] * 2 + [MPath.LINETO] * 29 + [MPath.CURVE3] * 2
    for resp in RESP:
        for g in ORDER:
            n = M.at[resp, g]
            if not n:
                continue
            l0 = lcur[resp]; l1 = l0 + (left[resp][0] - left[resp][1]) * n / M.loc[resp].sum()
            r0 = rcur[g]; r1 = r0 - (right[g][0] - right[g][1]) * n / M[g].sum()
            lcur[resp], rcur[g] = l1, r1
            verts = (arc_pts(l0, l1, R - RW) + [(0, 0), pt(r0, R - RW)] + arc_pts(r0, r1, R - RW)[1:]
                     + [(0, 0), pt(l0, R - RW)])
            ax.add_patch(PathPatch(MPath(verts, codes), fc=RCOL[resp], ec="none", alpha=0.8))

    lys = []
    for resp, (a0, a1) in left.items():
        cols = ARC[resp] if ARC else [RCOL[resp]]
        for i, c in enumerate(cols):
            ax.add_patch(Wedge((0, 0), R - i * RW / len(cols), np.degrees(a1), np.degrees(a0), width=RW / len(cols),
                               fc=c, ec="none"))
        ax.add_patch(Wedge((0, 0), R, np.degrees(a1), np.degrees(a0), width=RW, fc="none", ec="white", lw=0.5))
        lys.append(pt((a0 + a1) / 2, R + 0.03)[1])
    for _ in range(200):
        moved = False
        for i in range(len(lys) - 1):
            overlap = (lys[i] - LINE) - (lys[i + 1] + LINE) - 0.015
            if overlap < 0:
                lys[i] -= overlap / 2; lys[i + 1] += overlap / 2; moved = True
        if not moved:
            break
    for (resp, (a0, a1)), ly in zip(left.items(), lys):
        lx = pt((a0 + a1) / 2, R + 0.03)[0]
        near = 0.0 if (ly - LINE) < 0 < (ly + LINE) else min(abs(ly - LINE), abs(ly + LINE))
        x = -(max(-lx, np.sqrt(max(R ** 2 - near ** 2, 0))) + 0.07)
        ax.text(x, ly, resp.replace("dehulling, ", "dehulling,\n") + f" ({M.loc[resp].sum()})" if resp.startswith("malting and")
                else f"{resp}\n({M.loc[resp].sum()})", ha="right", va="center", fontsize=FS_SMALL, linespacing=0.95)

    labs = []
    for g, (a0, a1) in right.items():
        ax.add_patch(Wedge((0, 0), R, np.degrees(a1), np.degrees(a0), width=RW, fc="#7f7f7f", ec="white", lw=0.5))
        labs.append([g, pt((a0 + a1) / 2, R + 0.03)[1], LINE * (g.count("\n") + 1)])
    for _ in range(200):
        moved = False
        for a, b in zip(labs, labs[1:]):
            overlap = (a[1] - a[2] / 2) - (b[1] + b[2] / 2) - 0.015
            if overlap < 0:
                a[1] -= overlap / 2; b[1] += overlap / 2; moved = True
        if not moved:
            break
    for (g, y, _), (a0, a1) in zip(labs, right.values()):
        mid = (a0 + a1) / 2
        p0, p1 = pt(mid, R + 0.015), pt(mid, R + 0.07)
        ax.plot([p0[0], p1[0], COL_X - 0.025], [p0[1], p1[1], y], c="#7f7f7f", lw=0.4, solid_joinstyle="round")
        ax.text(COL_X, y, f"{g} ({M[g].sum()})", ha="left", va="center", fontsize=FS_SMALL, linespacing=0.95)


meta = pd.read_parquet(P / "features" / "metadata.parquet")
raw = pd.read_parquet(P / "features" / "feature_table_raw.parquet")
GROUPS = [("control", "red"), ("control", "cream"), ("control", "brown"), ("dehulled", "red"), ("dehulled", "brown"),
          ("malted", "red"), ("malted", "cream"), ("malted", "brown")]
COMPOUNDS = [(1511, "Naringenin"), (2057, "3'-Prenyldaidzein"), (1314, "Genistin"),
             (1154, "Rutin"), (522, "Catechin"), (884, "Procyanidin A2")]


def boxes(ax, fid, name, groups, ylabel):
    """Per-group box + replicates (variety colour = measured, white = no signal, imputed)."""
    xs = np.arange(len(groups)) + np.cumsum([0] + [0.6 * (a[0] != b[0]) for a, b in zip(groups, groups[1:])])
    for x, (t, v) in zip(xs, groups):
        s = meta.index[(meta.treatment == t) & (meta.variety == v)]
        y = X.loc[fid, s].to_numpy()
        ax.boxplot([y], positions=[x], widths=0.75, patch_artist=True, showfliers=False, showcaps=False,
                   boxprops=dict(facecolor=VCOL[v], edgecolor="black", lw=0.4), medianprops=dict(color="black", lw=0.6),
                   whiskerprops=dict(color="black", lw=0.4))
        det = raw.loc[fid, s].notna().to_numpy()
        ax.scatter(np.full(len(y), x), y, s=5, lw=0.3, edgecolors="black", c=np.where(det, VCOL[v], "white"), zorder=3)
    blocks = pd.Series(xs, index=[t for t, _ in groups]).groupby(level=0, sort=False).mean()
    ax.set_xticks(blocks.to_numpy() if len(blocks) > 1 else [], [t[0].upper() for t in blocks.index] if len(blocks) > 1 else [])
    ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    ax.set_title(name, fontsize=FS_SMALL, pad=2, linespacing=0.95)
    ax.tick_params(length=1.5, labelsize=FS_SMALL, pad=1)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ylabel:
        ax.set_ylabel("log$_2$ abundance", fontsize=FS_SMALL, labelpad=1)


CONTRASTS = [("control", "red"), ("control", "cream"), ("control", "brown"), ("dehulled", "red"), ("dehulled", "brown"), ("malted", "red"), ("malted", "cream"), ("malted", "brown")]
BRANCHES = [EARLY, "Isoflavonoids", "Anthocyanidins &\ndihydroflavonols", "Flavonols", "Flavan-3-ols &\nproanthocyanidins",
            "Other flavonoids"]
VMAX = 6


def heat(ax, cax):
    """c."""
    fl = d[~d.response.isin(["unchanged", "opposite", "mixed"]) & d.npc_superclass.isin(["Flavonoids", "Isoflavonoids"])].copy()
    fl["grp"] = fl.apply(group, axis=1)
    C = pd.concat({f"{v}/control": X.loc[fl.index, meta.index[(meta.treatment == "control") & (meta.variety == v)]]
                   .mean(axis=1) for v in VARIETIES}, axis=1)
    L = pd.concat([C.sub(C.mean(axis=1), axis=0)]
                  + [pd.read_parquet(P / "stats" / f"{v}_{t}_vs_control.parquet").log2fc.reindex(fl.index).rename(f"{v}/{t}")
                     for t, v in CONTRASTS if t != "control"], axis=1)
    rows, edges = [], []
    for g in BRANCHES:
        ids = L[fl.grp == g].iloc[:, 3:].mean(axis=1).sort_values(ascending=False).index.tolist()
        edges.append((g, len(rows), len(rows) + len(ids)))
        rows += ids
    im = ax.imshow(L.loc[rows].to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, interpolation="nearest")
    for g, a, b in edges:
        if a:
            ax.axhline(a - 0.5, c="white", lw=0.8)
        ax.plot([-0.9, -0.9], [a - 0.2, b - 0.8], c="black", lw=0.5, clip_on=False)
        ax.text(-1.3, (a + b - 1) / 2, f"{g} ({b - a})", ha="right", va="center", fontsize=FS_SMALL, linespacing=0.95)
    for x in (2.5, 4.5):
        ax.axvline(x, c="white", lw=0.8)
    ax.set_xticks(range(len(CONTRASTS)), [""] * len(CONTRASTS))
    ax.set_yticks([])
    ax.tick_params(length=0)
    for (t, v), x in zip(CONTRASTS, range(len(CONTRASTS))):
        ax.add_patch(plt.Rectangle((x - 0.4, len(rows) + 0.6), 0.8, 2.2, fc=VCOL[v], ec="black", lw=0.3, clip_on=False))
    for x, lab in [(1, "control"), (3.5, "dehulled"), (6, "malted")]:
        ax.text(x, len(rows) + 4, lab, ha="center", va="top", fontsize=FS_SMALL)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, cax=cax, extend="both", ticks=[-VMAX, 0, VMAX])
    cb.outline.set_linewidth(0.4); cax.tick_params(labelsize=FS_SMALL, length=1.5, width=0.4, pad=1)
    cb.set_label("log$_2$FC", fontsize=FS_SMALL, labelpad=1)
    return len(rows)


def structure(ax, fid):
    """The compound's skeleton, black on no background, rendered at the axes' print size (as in fig5_fungal_signals)."""
    ax.axis("off")
    smiles = ann.smiles.get(fid)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return
    box = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    dr = rdMolDraw2D.MolDraw2DCairo(round(box.width * fw * VECTOR_DPI), round(box.height * fh * VECTOR_DPI))
    dr.drawOptions().clearBackground = False
    dr.drawOptions().bondLineWidth = 2
    dr.drawOptions().padding = 0.02
    dr.drawOptions().useBWAtomPalette()
    rdMolDraw2D.PrepareAndDrawMolecule(dr, mol)
    dr.FinishDrawing()
    ax.imshow(plt.imread(io.BytesIO(dr.GetDrawingText()), format="png"))


def compounds(x0, pitch, bw):
    """d."""
    for i, (fid, name) in enumerate(COMPOUNDS):
        c, r = divmod(i, 3)
        x, y = x0 + c * pitch, 48 - r * 21
        boxes(fig.add_axes(rect(x, y, bw, 13)), fid, name, GROUPS, c == 0 and r == 1)   # 13 mm: clear gap above the next title
        sw = (pitch - bw - 7) if c == 0 else (W - 2 - (x + bw + 1))
        structure(fig.add_axes(rect(x + bw + 1, y - 3, sw, 20)), fid)


fig = plt.figure(figsize=(W * MM, H * MM))
CW = CHORD_H * XLIM / YLIM
if STACKED:
    draw(fig.add_axes(rect(21, 74, CW, CHORD_H)), M, RCOL)
    draw(fig.add_axes(rect(21, 4, CW, CHORD_H)), MV, VRCOL, VARC)
    n_heat = heat(fig.add_axes(rect(137, 78, 41, 58)), fig.add_axes(rect(181, 95, 2, 24)))
    compounds(114, 38, 16)
    letters = [(3, H - 2, "a"), (3, 68, "b"), (108, H - 2, "c"), (108, 68, "d")]
else:
    draw(fig.add_axes(rect(21, 78, CW, CHORD_H)), M, RCOL)
    draw(fig.add_axes(rect(110, 78, CW, CHORD_H)), MV, VRCOL, VARC)
    n_heat = heat(fig.add_axes(rect(40, 10, 45, 56)), fig.add_axes(rect(88, 26, 2, 24)))
    compounds(105, 43, 19)
    letters = [(3, H - 2, "a"), (96, H - 2, "b"), (3, 70, "c"), (96, 70, "d")]
for x, y, l in letters:
    fig.text(x / W, y / H, l, fontsize=FS_PANEL, fontweight="bold", va="top")

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=500 if ext == "png" else VECTOR_DPI)

print(f"wrote {OUT / f'{STEM}.pdf'} | {W} x {H} mm")
ann_d = d[d.npc_superclass.notna()]
print(f"changed features drawn: {int(M.to_numpy().sum())} (not drawn: opposite {(ann_d.response == 'opposite').sum()}, "
      f"mixed {(ann_d.response == 'mixed').sum()})")
print("per response:", M.sum(axis=1).to_dict())
print("per class:", {g.replace(chr(10), ' '): int(n) for g, n in M.sum().items()})
print(f"c: flavonoid / isoflavonoid features (rows): {n_heat}")
print(f"b: variety-signature features drawn: {int(MV.to_numpy().sum())}")
print("per signature:", MV.sum(axis=1).to_dict(), f"| graded, assigned by the larger log2FC step: {int((graded & d.npc_superclass.notna()).sum())}")
print("per class:", {g.replace(chr(10), ' '): int(n) for g, n in MV.sum().items()})
