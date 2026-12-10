"""Figure S6: public occurrences of the eight malt features that passed the fungal screen (abundance, fastMASST studies by context)."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
MM = 1 / 25.4
W, H = 190, 185
FS, FS_TICK, FS_SMALL, FS_PANEL = 7, 6, 6, 8
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

FEATURES = [1631, 2020, 2253, 1666, 1513, 574, 580, 3453]
GROUPS = [("control", "red"), ("control", "cream"), ("control", "brown"), ("dehulled", "red"), ("dehulled", "brown"),
          ("malted", "red"), ("malted", "cream"), ("malted", "brown")]
NAMES = {1631: "Aflatoxin B1", 2020: "O-Methylsterigmatocystin", 2253: "α-Cyclopiazonic acid"}
CONTEXT = {"fungus": ("Fungal culture", "#c2571a"), "fermented food": ("Fermented food", "#e0995e"),
           "human / animal": ("Human / animal", "#8e5ea2"), "plant": ("Plant", "#2e7d4f"),
           "bacterium": ("Bacterium", "#8c8c8c"), "environment": ("Environment", "#cbb8a0"),
           "reference standard": ("Reference standard", "#3f8fb0"), "other": ("Other", "#d4d4d4")}
STUDY = {
    "MSV000093591": "soil fungi", "MSV000086604": "Aspergillus Flavi", "MSV000089316": "quinone fungi",
    "MSV000092823": "apple fungi", "MSV000085360": "dark-tea fungi", "MSV000094076": "Aspergillus co-cultures",
    "MSV000079098": "fungal collection", "MSV000088268": "Amazon fungi", "MSV000088898": "fungi, cereal medium",
    "MSV000090870": "mushrooms", "MSV000090000": "environmental fungi", "MSV000089449": "cereal vinegars",
    "MSV000081665": "soy foods", "MSV000088473": "dark teas", "MSV000096584": "soy sauce", "MSV000082969": "cheetah feces",
    "MSV000093073": "feline feces", "MSV000091663": "animal feces", "MSV000085120": "animal bile",
    "MSV000096049": "human stool", "MSV000082797": "human, mouse", "MSV000084610": "human feces",
    "MSV000090341": "human urine", "MSV000082796": "medicinal plants", "MSV000085519": "herbal mixture",
    "MSV000084595": "Streptomyces", "MSV000079274": "mattress dust", "MSV000085272": "corals",
    "MSV000080492": "NIH standards", "MSV000080554": "NIH standards", "MSV000094528": "MSnLib standards",
    "MSV000093886": "Cannabis", "MSV000090145": "Nicotiana", "MSV000090317": "Fibraurea roots",
    "MSV000089363": "Oldenlandia", "MSV000091744": "Lantana", "ST003542": "follicular fluid",
    "MSV000079485": "fermentation festival", "MSV000083353": "benchmark mixtures"}


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


import masst_context
t = masst_context.t
t = t[t.feature_id.isin(FEATURES)]
t = t.assign(cat=t.cat.replace({"food": "other"}))
cat = t.groupby("study").cat.agg(lambda c: c.mode()[0])
cat[t[t.cat == "bacterium"].study.unique()] = "bacterium"
n = t.groupby(["study", "feature_id"]).file.nunique().unstack(fill_value=0)
order = []
for k in CONTEXT:
    s = cat[cat == k].index
    order += list(n.loc[s].sum(axis=1).sort_values(ascending=False).index)
n = n.loc[order, FEATURES]
assert set(n.index) <= set(STUDY), set(n.index) - set(STUDY)

meta = pd.read_parquet(P / "features" / "metadata.parquet")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
raw = pd.read_parquet(P / "features" / "feature_table_raw.parquet")
ms1 = pd.read_parquet(P / "features" / "ms1_features.parquet")


def name(f: int) -> str:
    return NAMES.get(f, f"feature {f} (m/z {ms1.at[f, 'mz']:.3f}, {ms1.at[f, 'rt']:.2f} min)")


ROW, GAP = 13.5, 3.0
TOP_LABELS = 44
BOTTOM = 10
y0 = BOTTOM + (len(FEATURES) - 1) * (ROW + GAP)
AX_X, AX_W = 15, 46
MX_X, MX_W = 76, 104
fig = plt.figure(figsize=(W * MM, H * MM))

for i, f in enumerate(FEATURES):
    ax = fig.add_axes(rect(AX_X, y0 - i * (ROW + GAP), AX_W, ROW))
    for j, (trt, var) in enumerate(GROUPS):
        smp = meta.index[(meta.treatment == trt) & (meta.variety == var)]
        v = X.loc[f, smp].to_numpy()
        seen = raw.loc[f, smp].notna().to_numpy()
        xs = j + np.array([-0.18, 0, 0.18])
        ax.scatter(xs[seen], v[seen], s=7, c=PAL[var], edgecolors="black", linewidths=0.3, zorder=3)
        ax.scatter(xs[~seen], v[~seen], s=7, c="white", edgecolors="0.45", linewidths=0.4, zorder=3)
        if trt == "malted":
            ax.axvspan(j - 0.45, j + 0.45, color="0.93", lw=0, zorder=0)
    ax.set_xlim(-0.6, 7.6)
    ax.set_xticks(range(8))
    ax.set_xticklabels([] if i < len(FEATURES) - 1 else [v[0].upper() for _, v in GROUPS])
    ax.tick_params(length=2, pad=1)
    ax.set_title(name(f), loc="left", fontsize=FS_SMALL, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if i == len(FEATURES) - 1:
        for lab, x in (("control", 1), ("dehulled", 3.5), ("malted", 6)):
            ax.text(x, -0.55, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS_SMALL)
fig.text(5 / W, (y0 - 3 * (ROW + GAP) + ROW / 2) / H, "log2 abundance", rotation=90, ha="center", va="center")

top = y0 + ROW
mx = fig.add_axes(rect(MX_X, BOTTOM, MX_W, top - BOTTOM))
rows_y = {f: -i for i, f in enumerate(FEATURES)}
cols = list(n.index)
for c_i, st in enumerate(cols):
    for f in FEATURES:
        k = n.at[st, f]
        if k:
            mx.scatter(c_i, rows_y[f], s=3 + 75 * k / 48, c=CONTEXT[cat[st]][1], edgecolors="black", linewidths=0.3,
                       zorder=3)
row_span = (ROW + GAP)
mx.set_ylim(-(len(FEATURES) - 1) - (ROW / 2) / row_span, (ROW / 2) / row_span)
mx.set_xlim(-0.7, len(cols) - 0.3)
for f in FEATURES:
    mx.axhline(rows_y[f], color="0.88", lw=0.4, zorder=0)
mx.set_xticks(range(len(cols)))
deposits = t.groupby("study").dataset.nunique()
mx.set_xticklabels([f"{s}  {STUDY[s]}" + (f" (×{deposits[s]})" if deposits[s] > 1 else "") for s in cols],
                   rotation=90, fontsize=FS_SMALL)
mx.xaxis.tick_top()
mx.set_yticks([rows_y[f] for f in FEATURES])
mx.set_yticklabels([str(f) for f in FEATURES], fontsize=FS_SMALL)
mx.tick_params(length=0, pad=2)
for sp in mx.spines.values():
    sp.set_visible(False)
start = 0
for k, (lab, col) in CONTEXT.items():
    m = int((cat[cols] == k).sum())
    if not m:
        continue
    mx.add_patch(plt.Rectangle((start - 0.45, mx.get_ylim()[0]), m - 0.1, mx.get_ylim()[1] - mx.get_ylim()[0],
                               color=col, alpha=0.08, lw=0, zorder=0))
    start += m
for f in FEATURES:
    fig.text((MX_X + MX_W + 1) / W, (y0 - FEATURES.index(f) * (ROW + GAP) + ROW / 2) / H,
             f"{int(n[f].sum())}", fontsize=FS_SMALL, va="center")
fig.text((MX_X + MX_W + 1) / W, (top + 1) / H, "files", fontsize=FS_SMALL, va="bottom")
h = [Line2D([], [], ls="", marker="o", ms=4, mfc=col, mec="black", mew=0.3, label=lab) for lab, col in CONTEXT.values()]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(AX_X / W, (H - 5) / H), ncol=1, frameon=False, handletextpad=0.2, labelspacing=0.3,
           borderaxespad=0, title="study", title_fontsize=FS_SMALL, alignment="left")
hs = [Line2D([], [], ls="", marker="o", ms=np.sqrt(3 + 75 * k / 48), mfc="0.7", mec="black", mew=0.3, label=str(k))
      for k in (1, 5, 20, 48)]
fig.legend(handles=hs, loc="upper left", bbox_to_anchor=((AX_X + 31) / W, (H - 5) / H), ncol=1, frameon=False,
           handletextpad=0.3, labelspacing=0.6, borderaxespad=0, title="matched files", title_fontsize=FS_SMALL, alignment="left")

fig.text(2 / W, (H - 2) / H, "a", fontsize=FS_PANEL, fontweight="bold", va="top")
fig.text((MX_X - 12) / W, (H - 2) / H, "b", fontsize=FS_PANEL, fontweight="bold", va="top")

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"figS6_masst_occurrences.{ext}", dpi=500)
print("wrote", OUT / "figS6_masst_occurrences.pdf", f"| {W} x {H} mm |", len(cols), "studies")
print(n.sum(axis=0).to_dict())
