"""Figure 5: fungal source of the malting signal (mummichog pathways, mycotoxin box plots, MASST matches)."""
from __future__ import annotations

import io
import logging
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Patch
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent.parent
import fig_mummichog_scatter as scatter

P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
PAL = yaml.safe_load((ROOT / "projects" / "bambara_project_noC3" / "viz.yaml").read_text())["palette"]
WEAKEST = "weakest" in sys.argv[1:]
CORRECTED = "corrected" in sys.argv[1:]     # panel a on BH q across pathways; files prefixed corrected_
Q, FC = 0.05, 1.0
MM = 1 / 25.4
W, H = 190, 148
FS, FS_TICK, FS_SMALL, FS_PANEL = 7, 6, 6, 8
GROUPS = [("control", "red"), ("control", "cream"), ("control", "brown"),
          ("dehulled", "red"), ("dehulled", "brown"),
          ("malted", "red"), ("malted", "cream"), ("malted", "brown")]
COMPOUNDS = [(1631, "Aflatoxin B1"),
             (2020, "O-Methylsterigmatocystin (AFB1 precursor)"),
             (2253, "α-Cyclopiazonic acid")]
SHORT: dict[int, str] = {}
UNNAMED = {1513}
NAMES = {fid: name.split(" (")[0] for fid, name in COMPOUNDS}
SOURCES = {"Aspergillus": "#c2571a", "other fungal genera": "#e0995e", "fungi, genus not given": "#cbb8a0",
           "bacteria": "#8c8c8c", "plants": "#2e7d4f",
           "foods (incl. Global FoodOmics)": "#3f8fb0", "other": "#dcdcdc"}
FOODS, OTHER = list(SOURCES)[5:]

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
scatter.FS = FS
scatter.R = 0.045
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

meta = pd.read_parquet(P / "features" / "metadata.parquet")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
raw = pd.read_parquet(P / "features" / "feature_table_raw.parquet")
ms1 = pd.read_parquet(P / "features" / "ms1_features.parquet")
ann = pd.read_parquet(P / "annotations" / "merged.parquet")
stats = {p.stem: pd.read_parquet(p) for p in (P / "stats").glob("*.parquet")}


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


def boxes(ax, fid, name, bottom):
    """Panel b."""
    top = X.loc[fid].max()
    for i, (t, v) in enumerate(GROUPS):
        s = meta.index[(meta.treatment == t) & (meta.variety == v)]
        y = X.loc[fid, s]
        ax.boxplot([y], positions=[i], widths=0.62, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=PAL[v], edgecolor="black", linewidth=0.5),
                   medianprops=dict(color="black", linewidth=0.5), whiskerprops=dict(color="black", linewidth=0.5),
                   capprops=dict(color="black", linewidth=0.5))
        d = raw.loc[fid, s].notna().to_numpy()
        x = i + np.linspace(-0.13, 0.13, len(s))
        ax.scatter(x[d], y[d], c=PAL[v], edgecolors="black", linewidths=0.4, s=9, zorder=3)
        ax.scatter(x[~d], y[~d], facecolors="white", edgecolors="black", linewidths=0.4, s=9, zorder=3)
        if t == "malted":
            r = stats[f"{v}_malted_vs_control"].loc[fid]
            if r.p_adj < Q and abs(r.log2fc) > FC:
                ax.text(i, top + 0.3, "*", ha="center", va="bottom", fontsize=FS + 1)
    for xb in (2.5, 4.5):
        ax.axvline(xb, c="grey", lw=0.5, ls=":")
    ax.set_xticks(range(len(GROUPS)), [v[0].upper() for _, v in GROUPS] if bottom else [""] * len(GROUPS),
                  fontsize=FS_TICK)
    if bottom:
        for xc, lab in [(1, "control"), (3.5, "dehulled"), (6, "malted")]:
            ax.text(xc, -0.3, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS)
    ax.tick_params(length=2)
    ax.set_xlim(-0.7, len(GROUPS) - 0.3)
    ax.set_ylim(top=top + 3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{name}\nfeature {fid} · m/z {ms1.at[fid, 'mz']:.3f} · RT {ms1.at[fid, 'rt']:.2f} min",
                 fontsize=FS, linespacing=1.4)
    structure(ax, fid)


STRUCTURE_BOX = (0.0, 0.27, 0.55, 0.73)
VECTOR_DPI = 1000


def structure(ax, fid):
    """The compound's skeleton in the empty upper left of its box plot, drawn without a background."""
    smiles = ann.smiles.get(fid)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return
    fig_w_in, fig_h_in = ax.figure.get_size_inches()
    box = ax.get_position()
    _, _, bw, bh = STRUCTURE_BOX
    px_w = round(box.width * fig_w_in * bw * VECTOR_DPI)
    px_h = round(box.height * fig_h_in * bh * VECTOR_DPI)
    d = rdMolDraw2D.MolDraw2DCairo(px_w, px_h)
    d.drawOptions().clearBackground = False
    d.drawOptions().bondLineWidth = max(2, round(px_w / 160))
    d.drawOptions().padding = 0.02
    d.drawOptions().useBWAtomPalette()
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    inset = ax.inset_axes(STRUCTURE_BOX)
    inset.imshow(plt.imread(io.BytesIO(d.GetDrawingText()), format="png"))
    inset.axis("off")


def masst_counts():
    """Panel c data."""
    m = pd.read_csv(P / "analysis" / "masst" / "matches.tsv", sep="\t", low_memory=False)
    lin = pd.read_csv(P / "analysis" / "masst" / "reference" / "plant_masst_lineages.csv", low_memory=False)
    m = m.merge(lin[["Taxa_NCBI", "family"]].drop_duplicates("Taxa_NCBI"), on="Taxa_NCBI", how="left")
    mic, pla = m.masst == "microbe", m.masst == "plant"
    fungi = mic & (m.kingdom == "Fungi")
    groups = {"Aspergillus": fungi & (m.genus == "Aspergillus"),
              "other fungal genera": fungi & m.genus.notna() & (m.genus != "Aspergillus"),
              "fungi, genus not given": fungi & m.genus.isna(),
              "bacteria": mic & (m.domain == "Bacteria"), "plants": pla}
    c = pd.DataFrame({k: m[mask].groupby("feature_id").file_usi.nunique() for k, mask in groups.items()}).fillna(0).astype(int)
    fungal = c[list(SOURCES)[:3]].sum(axis=1)
    keep = (fungal >= 3) & (fungal >= 0.8 * (fungal + c.bacteria)) & (c.plants <= 2)
    shown = m[np.logical_or.reduce(list(groups.values()))]
    datasets = shown.USI.str.split(":").str[1].groupby(shown.feature_id).nunique()
    return c[keep].assign(fungal=fungal, datasets=datasets).sort_values(["fungal", "Aspergillus"])


def masst_distinct(features):
    """Panel c data: every fastMASST match of the features, one count per distinct file, by source; studies merged."""
    import masst_context
    t = masst_context.t
    t = t[t.feature_id.isin(features)].assign(labelled=lambda d: d.masst.notna())
    t = t.sort_values("labelled", ascending=False).drop_duplicates(["feature_id", "file"])
    genus = t.masst_genus.where(t.masst_genus.notna(), t.redu_NCBIGenus.where(t.redu_NCBIGenus != "missing value"))
    t["src"] = t.cat.map({"bacterium": "bacteria", "plant": "plants", "food": FOODS, "fermented food": FOODS}).fillna(OTHER)
    fungus = t.cat == "fungus"
    t.loc[fungus, "src"] = np.where(genus[fungus].isna(), "fungi, genus not given",
                                    np.where(genus[fungus] == "Aspergillus", "Aspergillus", "other fungal genera"))
    c = pd.crosstab(t.feature_id, t.src).reindex(index=features, columns=list(SOURCES), fill_value=0)
    fungal = c[list(SOURCES)[:3]].sum(axis=1)
    return c.assign(fungal=fungal, datasets=t.groupby("feature_id").study.nunique()).sort_values(["fungal", "Aspergillus"])


def bars(ax, c):
    """Panel c."""
    y = np.arange(len(c))
    left = np.zeros(len(c))
    for src, colour in SOURCES.items():
        ax.barh(y, c[src], left=left, height=0.68, color=colour, edgecolor="white", linewidth=0.4,
                label=src, zorder=2)
        left += c[src]
    for i, (total, n_ds) in enumerate(zip(left, c.datasets)):
        ax.text(total + 0.6, i, f"{int(total)} files · {n_ds} stud{'ies' if n_ds > 1 else 'y'}", va="center",
                fontsize=FS_SMALL, color="#4a4a4a")
    ax.set_yticks(y, [label(f) for f in c.index], fontsize=FS_TICK)
    for lab, f in zip(ax.get_yticklabels(), c.index):
        if f in [fid for fid, _ in COMPOUNDS]:
            lab.set_fontweight("bold")
    ax.set_xlabel("matched public files")
    ax.set_xlim(0, left.max() * 1.35)
    ax.set_ylim(-0.7, len(c) - 0.3)
    ax.tick_params(length=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Patch(facecolor=v, label=k) for k, v in SOURCES.items()], loc="lower right",
              fontsize=FS_SMALL, frameon=False, handlelength=1.2, handleheight=0.9, ncol=1, borderaxespad=0.2,
              labelspacing=0.35)


def label(f):
    """Feature label for panel c, named as in panel b; m/z and RT where there is no confident annotation."""
    if f in NAMES:
        return f"feature {f} · {NAMES[f]}"
    name = ann.compound_name.get(f) if pd.notna(ann.confidence.get(f)) and f not in UNNAMED else None
    if not isinstance(name, str):
        return f"feature {f} · m/z {ms1.at[f, 'mz']:.3f} · RT {ms1.at[f, 'rt']:.2f}"
    name = re.sub(r"^Massbank:\w+ ", "", name).split(" [M")[0].split("|")[0]
    return f"feature {f} · {SHORT.get(f, name[:23] + '…' if len(name) > 24 else name)}"


fig = plt.figure(figsize=(W * MM, H * MM))
ax_a = fig.add_axes(rect(13, 81, 52, 54))
scatter.draw(ax_a, WEAKEST, key_rect=rect(68, 64, 27, 14), corrected=CORRECTED)
ax_a.get_legend().set_title("KEGG pathways present in", prop={"size": FS})
ax_a.get_legend().set_bbox_to_anchor((-0.1, -0.32), transform=ax_a.transAxes)
for i, (fid, name) in enumerate(COMPOUNDS):
    boxes(fig.add_axes(rect(130, 118 - 27 * i, 55, 17)), fid, name, bottom=i == len(COMPOUNDS) - 1)
fig.text(126 / W, 100 / H, "log$_2$ abundance", rotation=90, va="center", ha="right", fontsize=FS)
bars(fig.add_axes(rect(52, 10, 132, 38)), masst_distinct(list(masst_counts().index)))
for x, y, letter in [(3, 146, "a"), (120, 146, "b"), (3, 51, "c")]:
    fig.text(x / W, y / H, letter, fontsize=FS_PANEL, fontweight="bold", va="top")
for ext in ("pdf", "svg", "png"):
    dpi = 500 if ext == "png" else VECTOR_DPI
    fig.savefig(OUT / f"{'corrected_' if CORRECTED else ''}fig5_fungal_signals{'_weakest' if WEAKEST else ''}.{ext}", dpi=dpi)
print("wrote", OUT / f"{'corrected_' if CORRECTED else ''}fig5_fungal_signals{'_weakest' if WEAKEST else ''}.pdf", f"| {W} × {H} mm")
