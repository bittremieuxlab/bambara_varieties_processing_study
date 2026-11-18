"""Figure 1: PCA, clustered heatmap of significant features and volcano plots per contrast; writes Table S1."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage
from sklearn.metrics import adjusted_rand_score

from metabproject.stats.multivariate import run_hca, run_pca
from metabproject.viz._style import load_markers_yaml, load_palette_yaml

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
TABLES = ROOT / "output" / "tables"
PAL = load_palette_yaml(P)
MARK = load_markers_yaml(P)
VARIETIES = ["red", "cream", "brown"]
TREATMENTS = ["control", "dehulled", "malted"]
Q, FC = 0.05, 1.0
ALL_FEATURES = "--all-features" in sys.argv
STEM = "fig1_overview_allfeatures" if ALL_FEATURES else "fig1_overview"
MM = 1 / 25.4
W, H = 190, 148
FS, FS_TICK, FS_SMALL, FS_PANEL = 7, 6, 6, 8

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

meta = pd.read_parquet(P / "features" / "metadata.parquet")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
stats = {p.stem: pd.read_parquet(p) for g in ("*_vs_control.parquet", "control_*.parquet")
         for p in (P / "stats").glob(g)}


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


def pca_panel(ax):
    """a."""
    pca = run_pca(X, n_components=5, scale=True)
    s = pca.scores.join(meta)
    for v in VARIETIES:
        for t in TREATMENTS:
            sub = s[(s.variety == v) & (s.treatment == t)]
            if sub.empty:
                continue
            ax.scatter(sub.PC1, sub.PC2, c=PAL[v], marker=MARK[t], s=22,
                       edgecolors="black", linewidths=0.4, zorder=3)
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.5, zorder=0)
    var = pca.explained_variance_ratio
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2)

    variety_handles = [Line2D([], [], ls="", marker="o", mfc=PAL[v], mec="black", mew=0.4, ms=5, label=v)
                       for v in VARIETIES]
    treatment_handles = [Line2D([], [], ls="", marker=MARK[t], mfc="white", mec="black", mew=0.6, ms=5, label=t)
                         for t in TREATMENTS]
    leg1 = ax.legend(handles=variety_handles, title="variety", loc="lower left", bbox_to_anchor=(0.80, 0.17), alignment="left",
                      frameon=False, fontsize=FS_SMALL, title_fontsize=FS_SMALL, handletextpad=0.4,
                      labelspacing=0.3, borderaxespad=0.3)
    ax.add_artist(leg1)
    ax.legend(handles=treatment_handles, title="treatment", loc="lower left", bbox_to_anchor=(0.80, 0.0), alignment="left",
              frameon=False, fontsize=FS_SMALL, title_fontsize=FS_SMALL, handletextpad=0.4,
              labelspacing=0.3, borderaxespad=0.3)
    return pca


def significant_zscored():
    """b's matrix."""
    sig = set()
    for s in stats.values():
        sig |= set(s.index[(s.p_adj < Q) & (s.log2fc.abs() > FC)])
    Z = X if ALL_FEATURES else X.loc[sorted(sig)]
    return Z.sub(Z.mean(axis=1), axis=0).div(Z.std(axis=1), axis=0)


def heatmap_panel(ax_dendro, ax_strip, ax_heat, ax_cbar):
    """b."""
    Z = significant_zscored()
    hca = run_hca(Z, metric="euclidean", linkage_method="ward")
    d = dendrogram(hca.linkage_matrix, labels=Z.columns.tolist(), no_plot=True)
    col_order = d["ivl"]
    row_link = linkage(Z.to_numpy(), method="ward", metric="euclidean")
    row_order = Z.index[leaves_list(row_link)]

    dendrogram(hca.linkage_matrix, labels=Z.columns.tolist(), ax=ax_dendro, color_threshold=0,
               above_threshold_color="#666666")
    ax_dendro.set_xticks([]); ax_dendro.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax_dendro.spines[side].set_visible(False)
    ax_dendro.set_ylabel("")

    for row, kind, keys in [(0, "variety", VARIETIES), (1, "treatment", TREATMENTS)]:
        colours = [PAL[meta.at[s, kind]] for s in col_order]
        ax_strip.bar(range(len(col_order)), 1, bottom=row, width=1, color=colours, edgecolor="none")
    ax_strip.set_xlim(0, len(col_order))
    ax_strip.set_ylim(0, 2)
    ax_strip.set_xticks([])
    ax_strip.set_yticks([0.5, 1.5], ["variety", "treatment"], fontsize=FS_TICK)
    ax_strip.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax_strip.spines[side].set_visible(False)

    M = Z.loc[row_order, col_order].to_numpy()
    im = ax_heat.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
    ax_heat.set_xticks([]); ax_heat.set_yticks([])
    ax_heat.set_xlabel(f"all {len(Z):,} features" if ALL_FEATURES else f"{len(Z):,} features significant in ≥ 1 contrast",
                       fontsize=FS)
    for side in ax_heat.spines:
        ax_heat.spines[side].set_linewidth(0.5)

    cbar = plt.colorbar(im, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=FS_TICK, length=2)
    cbar.ax.set_title("z-score", fontsize=FS_SMALL, pad=3)

    labels = fcluster(hca.linkage_matrix, t=8, criterion="maxclust")
    ari = adjusted_rand_score(meta.loc[Z.columns, "variety_treatment"], labels)
    return ari


UP, DOWN = "#d6604d", "#4393c3"
NS = "#d4d4d4"


def volcano_points(contrast):
    """One stats table as volcano points."""
    s = stats[contrast]
    sig = np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0)
    pts = pd.DataFrame({"x": s.log2fc, "y": -np.log10(s.p_adj), "c": np.select([sig > 0, sig < 0], [UP, DOWN], NS),
                        "z": np.where(sig != 0, 2, 1)})
    return pts, {"up": int((sig > 0).sum()), "down": int((sig < 0).sum())}


def treatment_breakdown(treatment):
    """Caption / supplementary-table counts."""
    vs = [v for v in VARIETIES if f"{v}_{treatment}_vs_control" in stats]
    S = {v: stats[f"{v}_{treatment}_vs_control"] for v in vs}
    sig = pd.DataFrame({v: np.sign(S[v].log2fc).where((S[v].p_adj < Q) & (S[v].log2fc.abs() > FC), 0) for v in vs})
    n = (sig != 0).sum(axis=1)
    shared = (n == len(vs)) & (sig.nunique(axis=1) == 1)
    counts = {"shared up": int((shared & (sig[vs[0]] > 0)).sum()), "shared down": int((shared & (sig[vs[0]] < 0)).sum()),
              "partial": int(((n > 1) & ~shared).sum())}
    counts.update({f"{v} only": int(((n == 1) & (sig[v] != 0)).sum()) for v in vs})
    return counts


def volcano_panel(ax, contrast):
    """c."""
    pts, counts = volcano_points(contrast)
    for z in sorted(pts.z.unique()):
        sub = pts[pts.z == z]
        ax.scatter(sub.x, sub.y, c=sub.c, s=2.5, lw=0, rasterized=True, zorder=z)
    ax.axhline(-np.log10(Q), ls="--", c="grey", lw=0.5, zorder=0)
    for x in (-FC, FC):
        ax.axvline(x, ls="--", c="grey", lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2)
    return counts


fig = plt.figure(figsize=(W * MM, H * MM))
ax_a = fig.add_axes(rect(12, 69, 78, 70))
pca = pca_panel(ax_a)

ax_dendro = fig.add_axes(rect(104, 127, 74, 12))
ax_strip = fig.add_axes(rect(104, 119, 74, 6))
ax_heat = fig.add_axes(rect(104, 69, 74, 48))
ax_cbar = fig.add_axes(rect(181, 83, 3, 20))
ari = heatmap_panel(ax_dendro, ax_strip, ax_heat, ax_cbar)

volcano_counts = {}
ax_c0 = None
groups = [("malted / control", [(f"{v}_malted_vs_control", v) for v in VARIETIES]),
          ("dehulled / control", [(f"{v}_dehulled_vs_control", v) for v in ("red", "brown")]),
          ("controls", [("control_red_vs_cream", "cream / red"), ("control_red_vs_brown", "brown / red"),
                        ("control_cream_vs_brown", "brown / cream")])]
x0, w = 12, 19
for label, contrasts in groups:
    gx0 = x0
    for contrast, title in contrasts:
        ax = fig.add_axes(rect(x0, 12, w, 32), sharey=ax_c0)
        volcano_counts[contrast] = volcano_panel(ax, contrast)
        ax.set_title(title, pad=3)
        ax.set_xlabel("log$_2$FC")
        ax.set_xticks([-10, 0, 10])
        if ax_c0 is None:
            ax.set_ylabel("$-$log$_{10}$(adjusted p)")
            ax_c0 = ax
        else:
            ax.tick_params(labelleft=False)
        x0 += w + 2.5
    gx1 = x0 - 2.5
    ax_bracket = fig.add_axes(rect(gx0, 49, gx1 - gx0, 1.5)); ax_bracket.axis("off")
    ax_bracket.plot([0, 0, 1, 1], [0, 1, 1, 0], c="black", lw=0.5, clip_on=False)
    ax_bracket.set_xlim(0, 1); ax_bracket.set_ylim(0, 1)
    fig.text((gx0 + gx1) / 2 / W, 51 / H, label, ha="center", va="bottom", fontsize=FS)
    x0 += 2.5
breakdown = {t: treatment_breakdown(t) for t in ("malted", "dehulled")}

volcano_handles = [Line2D([], [], ls="", marker="o", mfc=c, mec="none", ms=3.5, label=l)
                   for c, l in [(UP, "up"), (DOWN, "down"), (NS, "not significant")]]
fig.legend(handles=volcano_handles, loc="upper left", bbox_to_anchor=(8 / W, 58 / H), ncol=3,
           fontsize=FS_SMALL, frameon=False, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.1)

for x, y, letter in [(3, 141, "a"), (101, 141, "b"), (3, 58, "c")]:
    fig.text(x / W, y / H, letter, fontsize=FS_PANEL, fontweight="bold", va="top")

treatment_patches = [Patch(facecolor=PAL[t], edgecolor="none", label=t) for t in TREATMENTS]
fig.legend(handles=treatment_patches, loc="upper left", bbox_to_anchor=(118 / W, 147 / H), ncol=3,
           fontsize=FS_SMALL, frameon=False, handlelength=1.0, handleheight=0.9, columnspacing=1.0,
           borderaxespad=0.1)

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=500)

var = pca.explained_variance_ratio
print(f"wrote {OUT / f'{STEM}.pdf'} | {W} x {H} mm")
print(f"PCA explained variance (scaled): PC1-3 = {var[0]:.1%} / {var[1]:.1%} / {var[2]:.1%}")
print(f"HCA (euclidean, Ward) on z-scored {'all' if ALL_FEATURES else 'significant'} features, k=8 ARI vs variety_treatment: {ari:.3f}")
print(f"volcano feature counts (c): {volcano_counts}")
print(f"treatment breakdown (caption / table): {breakdown}")

TABLES.mkdir(exist_ok=True)
ratio = {c: (f"{label.split(' / ')[0]} / control, {title}" if label != "controls" else f"{title}, control")
         for label, contrasts in groups for c, title in contrasts}
table = [("per contrast", ratio[c], k, n) for c, counts in volcano_counts.items() for k, n in counts.items()]
table += [("shared across varieties", t, k, n) for t, counts in breakdown.items() for k, n in counts.items()]
pd.DataFrame(table, columns=["section", "contrast", "category", "n_features"]).to_csv(
    TABLES / "tableS1_volcano_counts.csv", index=False)
