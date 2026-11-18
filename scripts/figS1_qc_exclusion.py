"""Figure S1: PCA with cream/dehulled included (a) and with the QC injection projected (b)."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from metabproject.stats.multivariate import run_pca
from metabproject.viz._style import load_markers_yaml, load_palette_yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "figures"
STEM = "figS1_qc_exclusion"
PAL = load_palette_yaml(ROOT / "projects" / "bambara_project_noC3")
MARK = load_markers_yaml(ROOT / "projects" / "bambara_project_noC3")
VARIETIES = ["red", "cream", "brown"]
TREATMENTS = ["control", "dehulled", "malted"]
MM = 1 / 25.4
W, H = 190, 80
FS, FS_TICK, FS_SMALL, FS_PANEL = 7, 6, 6, 8

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


def pca_panel(ax, project, title):
    """a."""
    meta = pd.read_parquet(ROOT / "projects" / project / "features" / "metadata.parquet")
    X = pd.read_parquet(ROOT / "projects" / project / "features" / "feature_table.parquet")[meta.index]
    pca = run_pca(X, n_components=3, scale=True)
    draw(ax, pca.scores.join(meta), pca.explained_variance_ratio, title)
    print(f"{project}: {X.shape[0]} features x {X.shape[1]} samples")


def qc_panel(ax, project):
    """b."""
    meta = pd.read_parquet(ROOT / "projects" / project / "features" / "metadata.parquet")
    raw = pd.read_parquet(ROOT / "projects" / project / "features" / "feature_table_raw.parquet")[meta.index]
    cc = raw.dropna()
    M = np.log2(cc.div(meta.weight, axis=1)).T
    bio = meta.index[meta.group != "QC"]
    scaler = StandardScaler().fit(M.loc[bio])
    pca = PCA().fit(scaler.transform(M.loc[bio]))
    s = pd.DataFrame(pca.transform(scaler.transform(M))[:, :2], index=M.index, columns=["PC1", "PC2"]).join(meta)
    draw(ax, s, pca.explained_variance_ratio_, "24 samples + QC")
    q, sd = s.loc[s.group == "QC", ["PC1", "PC2"]].iloc[0], s.loc[bio, ["PC1", "PC2"]].std()
    print(f"{project}: {len(raw)} -> {len(cc)} complete-case features; QC at ({q.PC1:.1f}, {q.PC2:.1f}), "
          f"({q.PC1 / sd.PC1:.1f}, {q.PC2 / sd.PC2:.1f}) sample SD")


def draw(ax, s, var, title):
    for v in VARIETIES:
        for t in TREATMENTS:
            sub = s[(s.variety == v) & (s.treatment == t)]
            ax.scatter(sub.PC1, sub.PC2, c=PAL[v], marker=MARK[t], s=22, edgecolors="black", linewidths=0.4, zorder=3)
    qc = s[s.group == "QC"]
    ax.scatter(qc.PC1, qc.PC2, c="black", marker="*", s=70, edgecolors="none", zorder=4)
    for name, r in qc.iterrows():
        ax.annotate("QC", (r.PC1, r.PC2), xytext=(4, 2), textcoords="offset points", fontsize=FS_SMALL)
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.5, zorder=0)
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.set_title(title, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2)
    print(f"  PC1-2 {var[0]:.1%} / {var[1]:.1%}")


fig = plt.figure(figsize=(W * MM, H * MM))
ax_a = fig.add_axes(rect(14, 12, 68, 62))
ax_b = fig.add_axes(rect(98, 12, 68, 62))
pca_panel(ax_a, "bambara_project_wC3", "27 samples, cream/dehulled included")
qc_panel(ax_b, "bambara_project_noC3_QC")

handles = ([Line2D([], [], ls="", marker="o", mfc=PAL[v], mec="black", mew=0.4, ms=5, label=v) for v in VARIETIES]
           + [Line2D([], [], ls="", marker=MARK[t], mfc="white", mec="black", mew=0.6, ms=5, label=t) for t in TREATMENTS]
           + [Line2D([], [], ls="", marker="*", mfc="black", mec="none", ms=7, label="QC")])
fig.legend(handles=handles, loc="center left", bbox_to_anchor=(170 / W, 43 / H), frameon=False,
           fontsize=FS_SMALL, handletextpad=0.4, labelspacing=0.4)
for letter, x in (("a", 2), ("b", 86)):
    fig.text(x / W, 77 / H, letter, fontsize=FS_PANEL, fontweight="bold", va="top")

OUT.mkdir(exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=500)
print("wrote", OUT / f"{STEM}.pdf")
