"""Figure S7: the O-methylsterigmatocystin series (network component, structures, public fastMASST files per study)."""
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
import yaml
from matplotlib.patches import Circle, FancyArrowPatch, Patch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
MM = 1 / 25.4
SPECTRA = "spectra" in sys.argv[1:]
CORR = "correlation" in sys.argv[1:] and not SPECTRA
PREFIX = "spectra_" if SPECTRA else "correlation_" if CORR else ""
OFF = 50 if SPECTRA else 8 if CORR else 0
W, H = 190, 88 + OFF
FS, FS_TICK, FS_SMALL, FS_PANEL = 7, 6, 6, 8
VECTOR_DPI = 1000
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

SERIES = [2020, 1666, 1513]
FORMULA = {2020: "C$_{19}$H$_{14}$O$_6$", 1666: "C$_{19}$H$_{14}$O$_7$", 1513: "C$_{19}$H$_{14}$O$_8$"}
NAME = {2020: "O-MeSt", 1666: "HOMST or\n6-methoxysterigmatocystin", 1513: "dihydroxy-O-MeSt (predicted)"}
STUDY = {"MSV000086604": ("Aspergillus sect. Flavi (MSV000086604)", "#c2571a"),
         "MSV000088268": ("Amazon fungi (MSV000088268, 6 deposits)", "#e0995e"),
         "MSV000093591": ("soil fungi (MSV000093591)", "#f2c9a1"),
         "MSV000080554": ("NIH natural product standards (MSV000080554)", "#3f8fb0")}
FURAN = (0.75, 0.86, 0.96)


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


ms1 = pd.read_parquet(P / "features/ms1_features.parquet")
edges = pd.read_parquet(P / "network/edges.parquet")
edges = edges[edges.feature_id_1.isin(SERIES) & edges.feature_id_2.isin(SERIES)]
assert len(edges) == 3 and set(edges.component_id) == {311}
ann = pd.read_parquet(P / "annotations/merged.parquet")
bt = pd.read_csv(P / "analysis/biotransformer/omest_products.tsv", sep="\t").set_index("id")
assert "1513" in str(bt.at["OMeSt_BT036", "features_MH"])
assert "aflatoxin B1" in str(ann.at[1631, "compound_name_gnps"])

import masst_context
t = masst_context.t
t = t[t.feature_id.isin(SERIES)]
files = t.groupby(["feature_id", "study"]).file.nunique().unstack(fill_value=0)
assert set(files.columns) <= set(STUDY), set(files.columns) - set(STUDY)

fig = plt.figure(figsize=(W * MM, H * MM))

NX, NY, NW, NH = 3, 36 + OFF, 62, 48
ax = fig.add_axes(rect(NX, NY, NW, NH))
ax.set_xlim(0, NW); ax.set_ylim(0, NH); ax.set_aspect("equal"); ax.axis("off")
pos = {2020: np.array([11.0, 16.0]), 1666: np.array([31.0, 33.0]), 1513: np.array([51.0, 16.0])}
for e in edges.itertuples():
    a, b = pos[e.feature_id_1], pos[e.feature_id_2]
    ax.plot(*zip(a, b), color="#a3a3a3", lw=0.3 + 1.6 * (e.cosine - 0.7) / 0.3, solid_capstyle="round", zorder=1)
    nO = round(abs(e.delta_mz) / 15.995)
    m = (a + b) / 2
    ax.text(*m, f"{e.cosine:.2f}\n+{abs(e.delta_mz):.3f} ({'+O' if nO == 1 else '+2O'})", fontsize=FS_SMALL,
            ha="center", va="center", linespacing=1.1, bbox=dict(fc="white", ec="none", pad=0.6), zorder=2)
for f, p in pos.items():
    ax.add_patch(Circle(p, 3.6, facecolor=PAL["malted"], edgecolor="black", lw=0.5, zorder=3))
    ax.text(*p, str(f), fontsize=FS_SMALL, ha="center", va="center", color="white", fontweight="bold", zorder=4)
    up = f == 1666
    ax.text(p[0], p[1] + (4.5 if up else -4.5),
            f"{NAME[f]}\n{FORMULA[f]}\nm/z {ms1.at[f, 'mz']:.3f}, {ms1.at[f, 'rt']:.2f} min",
            fontsize=FS_SMALL, ha="center", va="bottom" if up else "top", linespacing=1.15)

BOND_MM = 2.3


def mol_image(mol, hl=()):
    """Black skeleton at print scale (one bond length for all), bisfuran shaded; returns (image, w mm, h mm)."""
    px = BOND_MM * MM * VECTOR_DPI
    d = rdMolDraw2D.MolDraw2DCairo(3000, 2000)
    o = d.drawOptions()
    o.fixedBondLength, o.bondLineWidth, o.padding = px, 3, 0.01
    o.minFontSize = o.maxFontSize = round(6 / 72 * VECTOR_DPI)
    o.clearBackground = False
    o.useBWAtomPalette()
    o.highlightRadius = 0.35
    o.fillHighlights = True
    acol = {a: FURAN for a in hl}
    bcol = {b.GetIdx(): FURAN for b in mol.GetBonds() if b.GetBeginAtomIdx() in acol and b.GetEndAtomIdx() in acol}
    d.DrawMolecule(mol, highlightAtoms=list(acol), highlightBonds=list(bcol),
                   highlightAtomColors=acol, highlightBondColors=bcol)
    d.FinishDrawing()
    img = Image.open(io.BytesIO(d.GetDrawingText()))
    img = img.crop(img.getbbox())
    return img, img.width / VECTOR_DPI * 25.4, img.height / VECTOR_DPI * 25.4


def furan_atoms(mol):
    """Atoms of the five-membered O-containing rings (the bisfuran)."""
    return sorted({a for r in mol.GetRingInfo().AtomRings()
                   if len(r) == 5 and any(mol.GetAtomWithIdx(i).GetSymbol() == "O" for i in r) for a in r})


omest = Chem.MolFromSmiles(ann.at[2020, "smiles_gnps"])
Chem.RemoveStereochemistry(omest)
rdDepictor.Compute2DCoords(omest)
cand = Chem.MolFromSmiles(bt.at["OMeSt_BT036", "smiles"])
Chem.RemoveStereochemistry(cand)
rdDepictor.GenerateDepictionMatching2DStructure(cand, omest)
added = [a.GetIdx() for a in cand.GetAtoms() if a.GetIdx() not in set(cand.GetSubstructMatch(omest))]
assert len(added) == 2 and all(cand.GetAtomWithIdx(a).GetSymbol() == "O" for a in added)
afb1 = Chem.MolFromSmiles(ann.at[1631, "smiles_gnps"])
Chem.RemoveStereochemistry(afb1)
core = Chem.MolFromSmarts(rdFMCS.FindMCS([omest, afb1], ringMatchesRingOnly=True, completeRingsOnly=True,
                                         timeout=10).smartsString)
conf = omest.GetConformer()
rdDepictor.Compute2DCoords(afb1, coordMap={a: Point2D(conf.GetAtomPosition(o).x, conf.GetAtomPosition(o).y)
                                           for o, a in zip(omest.GetSubstructMatch(core), afb1.GetSubstructMatch(core))})


def place(mol, cx, cy, title, sub=""):
    """Structure centred on (cx, cy) mm, title above, optional note below; returns its (left, right, bottom, top)."""
    img, w, h = mol_image(mol, furan_atoms(mol))
    im = fig.add_axes(rect(cx - w / 2, cy - h / 2, w, h))
    im.imshow(img); im.axis("off")
    fig.text(cx / W, (cy + h / 2 + 1.2) / H, title, fontsize=FS_SMALL, ha="center", va="bottom", fontweight="bold")
    if sub:
        fig.text(cx / W, (cy - h / 2 - 1.8) / H, sub, fontsize=FS_SMALL, ha="center", va="top", linespacing=1.15)
    return cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2


def arrow(p, q, label, lx, ly, **kw):
    fig.patches.append(FancyArrowPatch((p[0] / W, p[1] / H), (q[0] / W, q[1] / H), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=6, lw=0.6, color="#555"))
    fig.text(lx / W, ly / H, label, fontsize=FS_SMALL, color="#333", **kw)


SY = 64 + OFF
f_l, f_r, _, _ = place(afb1, 88, SY, "aflatoxin B1 (1631)")
o_l, o_r, _, _ = place(omest, 129, SY, "O-MeSt (2020)")
c_l, c_r, _, _ = place(cand, 170, SY, "dihydroxy-O-MeSt (1513)",
                       "BioTransformer-predicted product\nSIRIUS COSMIC score 0.54\nMSI level 3")
arrow((o_l - 1.5, SY), (f_r + 1.5, SY), "OrdA", (o_l + f_r) / 2, SY + 1, ha="center", va="bottom")
arrow((o_r + 1.5, SY), (c_l - 1.5, SY), "+2 OH", (o_r + c_l) / 2, SY + 1, ha="center", va="bottom")

dx = fig.add_axes(rect(14, 9 if CORR else 9 + OFF, 86 if CORR else 100, 22))
order = SERIES[::-1]
left = pd.Series(0.0, index=order)
for s, (label, colour) in STUDY.items():
    v = files.reindex(index=order, columns=[s], fill_value=0)[s].astype(float)
    dx.barh(range(len(order)), v, left=left, height=0.62, color=colour, edgecolor="white", lw=0.4, label=label)
    left += v
for i, f in enumerate(order):
    c = t[t.feature_id == f].cosine
    dx.text(left[f] + 0.3, i, f"cosine {c.min():.2f}-{c.max():.2f}", va="center", fontsize=FS_SMALL)
dx.set_yticks(range(len(order)), [str(f) for f in order])
dx.set_xlim(0, left.max() * 1.35)
dx.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
dx.set_xlabel("matched public files")
dx.spines[["top", "right"]].set_visible(False)
dx.tick_params(length=2, pad=1)
LEG = (12, 42) if CORR else (132, 29 + OFF)
fig.legend(handles=[Patch(facecolor=c, label=l) for l, c in STUDY.values()], loc="upper left",
           bbox_to_anchor=(LEG[0] / W, LEG[1] / H), frameon=False, ncol=2 if CORR else 1, handlelength=1.0,
           columnspacing=1.2,
           borderaxespad=0)

SHARED = [15.023, 33.034, 44.026, 61.028, 62.037]
letters = [(2, 87 + OFF, "a"), (68, 87 + OFF, "b"), (2, 36 + OFF, "c")]
if SPECTRA:
    ms2 = pd.read_parquet(P / "spectra/ms2_spectra.parquet")
    LABEL = {2020: "O-MeSt (2020)", 1666: "1666", 1513: "1513"}
    for k, f in enumerate(SERIES):
        sp = ms2.loc[f]
        loss = sp.precursor_mz - np.asarray(sp.mz)
        rel = np.asarray(sp.intensity) / np.max(sp.intensity) * 100
        shared = np.array([min(abs(l - x) for x in SHARED) <= 0.01 for l in loss])
        assert shared.sum() == len(SHARED), (f, shared.sum())
        sx = fig.add_axes(rect(52, 33 - 11 * k, 132, 9))
        for x in SHARED:
            sx.axvline(x, color="#9a9a9a", lw=0.4, ls=(0, (2, 2)), zorder=0)
        sx.vlines(loss[~shared], 0, rel[~shared], color="#b0b0b0", lw=0.8)
        sx.vlines(loss[shared], 0, rel[shared], color=PAL["malted"], lw=0.9)
        sx.vlines([0], 0, rel[np.argmin(np.abs(loss))], color="black", lw=0.9)
        sx.set_xlim(-3, 180); sx.set_ylim(0, 108)
        sx.set_yticks([0, 100])
        sx.spines[["top", "right"]].set_visible(False)
        sx.tick_params(length=2, pad=1)
        if k < len(SERIES) - 1:
            sx.set_xticklabels([])
        else:
            sx.set_xlabel("neutral loss from the precursor (Da)", labelpad=1)
        if k == 0:
            for x, lab in ((15.023, "15.023 (CH$_3$)"), (33.034, "33.034"), (44.026, "44.026"),
                           (61.5, "61.028, 62.037")):
                sx.text(x, 112, lab, fontsize=FS_SMALL, ha="center", va="bottom")
        fig.text(38 / W, (33 - 11 * k + 4.5) / H, f"{LABEL[f]}\nm/z {sp.precursor_mz:.3f}", fontsize=FS_SMALL,
                 ha="right", va="center", linespacing=1.15)
    fig.text(43 / W, 21 / H, "relative intensity (%)", rotation=90, fontsize=FS_SMALL, ha="center", va="center")
    letters.append((2, 48, "d"))
if CORR:
    meta = pd.read_parquet(P / "features/metadata.parquet")
    X = pd.read_parquet(P / "features/feature_table.parquet")
    malt = meta.index[meta.treatment == "malted"]
    cx = fig.add_axes(rect(132, 9, 40, 30))
    for var in ("red", "cream", "brown"):
        smp = malt[meta.loc[malt, "variety"] == var]
        cx.scatter(X.loc[1631, smp], X.loc[1513, smp], s=12, c=PAL[var], edgecolors="black", linewidths=0.3,
                   label=var, zorder=3)
    r = np.corrcoef(X.loc[1631, malt], X.loc[1513, malt])[0, 1]
    cx.text(0.04, 0.98, f"r = {r:.2f}, n = {len(malt)}", transform=cx.transAxes, fontsize=FS_SMALL, va="top")
    cx.set_xlabel("aflatoxin B1, log2 abundance", labelpad=1)
    cx.set_ylabel("1513, log2 abundance", labelpad=1)
    cx.spines[["top", "right"]].set_visible(False)
    cx.tick_params(length=2, pad=1)
    cx.legend(loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.2, title="malted",
              title_fontsize=FS_SMALL)
    letters.append((118, 44, "d"))
for x, y, letter in letters:
    fig.text(x / W, y / H, letter, fontsize=FS_PANEL, fontweight="bold", va="top")
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{PREFIX}figS7_omest_series.{ext}", dpi=500 if ext == "png" else VECTOR_DPI)
print("wrote", OUT / f"{PREFIX}figS7_omest_series.pdf", f"| {W} x {H} mm")
print(files)
