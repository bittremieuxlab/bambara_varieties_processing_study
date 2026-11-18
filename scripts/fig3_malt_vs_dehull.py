"""Figure 3: malting and dehulling compared feature by feature, with named flavonoids and coumestrol."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
import fig_malt_vs_dehull_scatter as sc

P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
FS, FS_SMALL = 7, 6
VMAX = 6
VCOL = {"red": "#a42727", "cream": "#eece9e", "brown": "#48340f"}
VARIETIES = ["red", "brown"]
TREATMENTS = ["control", "dehulled", "malted"]
BLOCKS = [
    ("red: lowered more by dehulling than malting", [
        (1154, "rutin", "G"), (1484, "quercetin", "G+S"), (1454, "quercetin 7-O-rhamnoside", "G+S"),
        (1647, "methoxy-quercetin deoxyhexoside", "G")]),
    ("below detection on dehulling; lowered less by malting in red", [
        (953, "oenin (malvidin 3-glucoside)", "G"), (960, "spiro-flavan", "G")]),
    ("red: lowered by both; brown: mostly by malting", [
        (1247, "spiraeoside", "G+S"),
        (1105, "gossypin", "G")]),
    ("induced: by malting in red, by both in brown", [(1703, "coumestrol", "G+S"), (2322, "psoralidin", "G")]),
]
FEATS = [f for _, fs in BLOCKS for f, _, _ in fs]
NUM = {f: i + 1 for i, f in enumerate(FEATS)}
BOXES = [(953, "oenin"), (1154, "rutin"), (1247, "spiraeoside")]
LABEL_AT = {1: (-7, -10), 2: (-12, 3), 3: (-1.5, -11), 4: (-9, 8), 5: (-15.5, 0), 6: (-12, -10), 9: (-5, 12.5), 10: (4, 14),
            7: (2.5, -11.5), 8: (-7, -8)}
ZONES = [((-16, -9.5), "lowered by\ndehulling\n(99)", "left"), ((0, 16.5), "malting only (87)", "center"),
         ((16.5, -2.4), "dehulling only (52)", "right")]
FUNGAL = {1631: ("AFB1", (-2.5, 14)), 2253: ("CPA", (-2.5, 11.4)), 2020: ("O-MeSt", (-2.5, 8.6)),
          1159: ("fusaric acid", (-2.5, 6.2))}
NAMED = {311: ("caffeic acid\nglucuronide", (-16.5, 4), "left"), 146: ("3′-AMP", (4.5, -7), "center"),
         1216: ("hexyl dihexoside", (16.5, -5.6), "right"), 522: ("catechin", (-6.5, -8.5), "center"),
         2643: ("LPE 18:2", (-2, -7.5), "center"), 1046: ("daidzin", (1.5, -5.5), "center")}

MM = 1 / 25.4
W, H = 190, 150
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "lines.linewidth": 0.75,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


def letter(x, y, k):
    fig.text(x / W, y / H, k, fontsize=8, fontweight="bold", va="top")


meta = pd.read_parquet(P / "features" / "metadata.parquet")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
raw = pd.read_parquet(P / "features" / "feature_table_raw.parquet")
fig = plt.figure(figsize=(W * MM, H * MM))

data = {"a": sc.load(agree=True), "b": sc.load_variety("red"), "c": sc.load_variety("brown")}
lim = max(np.ceil(np.abs(d[["x", "y"]]).to_numpy().max()) for d in data.values()) + 0.5
titles = {"a": "red + brown", "b": "red", "c": "brown"}
for i, (k, d) in enumerate(data.items()):
    ax = fig.add_axes(rect(13 + i * 60.5, 86, 54, 54))
    sc.draw(ax, d, labels={}, lim=lim, legend=False, focus=None if k == "a" else f"{titles[k]} only")
    ax.set_title(titles[k], fontsize=FS, pad=3)
    if k != "a":
        ax.set_ylabel("")
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles, names, loc="lower right", fontsize=FS_SMALL - 0.5, frameon=False, handletextpad=0.1,
              borderaxespad=0.1, markerscale=1.2, labelspacing=0.2)
    if k == "a":
        ax.vlines([-1, 1], 1, lim, colors="#6e6e6e", linestyles=(0, (1, 1.5)), lw=0.5, zorder=0)
        ax.hlines([-1, 1], 1, lim, colors="#6e6e6e", linestyles=(0, (1, 1.5)), lw=0.5, zorder=0)
        for xy, text, ha in ZONES:
            ax.text(*xy, text, ha=ha, va="center", fontsize=FS_SMALL - 0.5, linespacing=0.95, zorder=5)
        for f, (lab, dxy) in FUNGAL.items():
            ax.scatter(d.at[f, "x"], d.at[f, "y"], s=14, facecolors="none", edgecolors="black", lw=0.5, zorder=4)
            ax.annotate(lab, (d.at[f, "x"], d.at[f, "y"]), xytext=dxy, ha="right", va="center", fontsize=FS_SMALL - 0.5,
                        zorder=5, path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
                        arrowprops=dict(arrowstyle="-", color="black", lw=0.4, shrinkA=1, shrinkB=2))
        for f, (lab, xy, ha) in NAMED.items():
            ax.scatter(d.at[f, "x"], d.at[f, "y"], s=14, facecolors="none", edgecolors="black", lw=0.5, zorder=4)
            ax.annotate(lab, (d.at[f, "x"], d.at[f, "y"]), xytext=xy, ha=ha, va="center", fontsize=FS_SMALL - 0.5,
                        linespacing=0.95, zorder=5, path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
                        arrowprops=dict(arrowstyle="-", color="black", lw=0.4, shrinkA=1, shrinkB=2))
    if k != "a":
        own = [f for f in FEATS if f in d.index and d.at[f, "side"] != "other"]
        ax.scatter(d.loc[own, "x"], d.loc[own, "y"], s=14, facecolors="none", edgecolors="black", lw=0.5, zorder=4)
        for f in own:
            ax.annotate(str(NUM[f]), (d.at[f, "x"], d.at[f, "y"]), xytext=LABEL_AT[NUM[f]], ha="center", va="center",
                        fontsize=FS_SMALL, fontweight="bold", zorder=5,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
                        arrowprops=dict(arrowstyle="-", color="black", lw=0.4, shrinkA=2.5, shrinkB=2))
    letter(3 + i * 60.5, H - 2, k)

C = pd.concat({v: X.loc[FEATS, meta.index[(meta.treatment == "control") & (meta.variety == v)]].mean(axis=1)
               for v in VARIETIES}, axis=1)
fc = {(t, v): pd.read_parquet(P / "stats" / f"{v}_{t}_vs_control.parquet").log2fc.reindex(FEATS)
      for t in TREATMENTS[1:] for v in VARIETIES}
cols = [("control", v) for v in VARIETIES] + list(fc)
L = pd.DataFrame({**{("control", v): C[v] for v in VARIETIES}, **fc})[cols]
slots = []
for title, fs in BLOCKS:
    slots.append(("title", title))
    slots += [("feature", f) for f, _, _ in fs]
M = np.full((len(slots), len(cols)), np.nan)
for i, (kind, item) in enumerate(slots):
    if kind == "feature":
        M[i] = L.loc[item].to_numpy()
nc = sum(t == "control" for t, _ in cols)
hx, hy, hw, hh = 43, 12, 4.5 * len(cols), 60
ax = fig.add_axes(rect(hx, hy, hw, hh))
FCM, AB = M.copy(), np.full_like(M, np.nan)
FCM[:, :nc], AB[:, :nc] = np.nan, M[:, :nc]
im_ab = ax.imshow(np.ma.masked_invalid(AB), aspect="auto", cmap="Greys", vmin=-4, vmax=13, interpolation="nearest")
im = ax.imshow(np.ma.masked_invalid(FCM), aspect="auto", cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, interpolation="nearest")
for i, (kind, item) in enumerate(slots):
    for j, (t, v) in enumerate(cols):
        if kind == "feature" and raw.loc[item, meta.index[(meta.treatment == t) & (meta.variety == v)]].isna().all():
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="//////", ec="#9a9a9a", lw=0))
ax.set_xlim(-0.5, len(cols) - 0.5)
for x in (nc - 0.5, nc + 1.5):
    ax.axvline(x, c="white", lw=3)
labels = {f: (lab, ev) for _, fs in BLOCKS for f, lab, ev in fs}
for i, (kind, item) in enumerate(slots):
    if kind == "title":
        ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(cols), 1, color="white", zorder=2))
        ax.text(len(cols) - 0.5, i + 0.15, item, ha="right", va="center", fontsize=FS_SMALL, fontweight="bold",
                clip_on=False, zorder=3)
    else:
        lab, _ = labels[item]
        ax.text(-0.8, i, f"{lab}  {NUM[item]}", ha="right", va="center", fontsize=FS_SMALL)
ax.set_xticks(range(len(cols)), [""] * len(cols))
ax.set_yticks([])
ax.tick_params(length=0)
y0 = len(slots) - 0.5 + 0.15
for x, (t, v) in enumerate(cols):
    ax.add_patch(plt.Rectangle((x - 0.4, y0), 0.8, 0.5, fc=VCOL[v], ec="black", lw=0.3, clip_on=False))
for x, t in [((nc - 1) / 2, "control"), (nc + 0.5, "dehulled"), (nc + 2.5, "malted")]:
    ax.text(x, len(slots) - 0.5 + 0.9, t, ha="center", va="top", fontsize=FS_SMALL, linespacing=0.95)
for sp in ax.spines.values():
    sp.set_visible(False)
cx = hx + hw + 2
cax = fig.add_axes(rect(cx, 44, 2, 22))
cb = fig.colorbar(im, cax=cax, extend="both", ticks=[-VMAX, 0, VMAX])
cb.outline.set_linewidth(0.4)
cax.tick_params(labelsize=FS_SMALL, length=1.5, width=0.4, pad=1)
cb.set_label("log$_2$FC vs control", fontsize=FS_SMALL, labelpad=1)
cax2 = fig.add_axes(rect(cx, 14, 2, 22))
cb2 = fig.colorbar(im_ab, cax=cax2, ticks=[-4, 0, 4, 8, 12])
cb2.outline.set_linewidth(0.4)
cax2.tick_params(labelsize=FS_SMALL, length=1.5, width=0.4, pad=1)
cb2.set_label("control log$_2$ abundance\n(hatched = not detected)", fontsize=FS_SMALL, labelpad=1, linespacing=0.95)
letter(3, 77, "d")

GROUPS = [(t, v) for t in TREATMENTS for v in VARIETIES]
xs = np.arange(len(GROUPS)) + np.repeat([0, 0.6, 1.2], 2)
lo = min(X.loc[f, raw.columns].min() for f, _ in BOXES) - 0.5
hi = max(X.loc[f, raw.columns].max() for f, _ in BOXES) + 0.5
for b, (fid, name) in enumerate(BOXES):
    a = fig.add_axes(rect(110 + b * 27, 9, 22, 63))   # bottom aligned with the heatmap swatches
    for x, (t, v) in zip(xs, GROUPS):
        s = meta.index[(meta.treatment == t) & (meta.variety == v)]
        y = X.loc[fid, s].to_numpy()
        a.boxplot([y], positions=[x], widths=0.75, patch_artist=True, showfliers=False, showcaps=False,
                  boxprops=dict(facecolor=VCOL[v], edgecolor="black", lw=0.4), medianprops=dict(color="black", lw=0.6),
                  whiskerprops=dict(color="black", lw=0.4))
        det = raw.loc[fid, s].notna().to_numpy()
        a.scatter(np.full(len(y), x), y, s=5, lw=0.3, edgecolors="black", c=np.where(det, VCOL[v], "white"), zorder=3)
    a.set_xticks([xs[0:2].mean(), xs[2:4].mean(), xs[4:6].mean()], ["C", "D", "M"])
    a.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    a.set_ylim(lo, hi)
    a.set_title(f"{NUM[fid]}  {name}", fontsize=FS_SMALL, pad=2)
    a.tick_params(length=1.5, labelsize=FS_SMALL, pad=1)
    a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    if b == 0:
        a.set_ylabel("log$_2$ abundance", fontsize=FS_SMALL, labelpad=1)
    else:
        a.set_yticklabels([])
letter(102, 77, "e")

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig3_malt_vs_dehull.{ext}", dpi=500)
print("wrote", OUT / "fig3_malt_vs_dehull.pdf", f"| {W} × {H} mm")
