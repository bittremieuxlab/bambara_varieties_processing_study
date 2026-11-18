"""Figure 5a: mummichog pathways, A. flavus against the cowpea plant control."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
PLANT, FUNGUS = "cowpea (plant control)", "A. flavus"
ALPHA = 0.05
FLOOR = -np.log10(1e-4)
MISSING = -0.55
PAL = yaml.safe_load((ROOT / "projects" / "bambara_project_noC3" / "viz.yaml").read_text())["palette"]
VARIETIES = ["red", "cream", "brown"]
PALE = "#ececec"
COLOURS = {"fungal map": "#c2571a", "plant map": "#2e7d4f", "both maps": "#4a5f9e", "neither": "#d4d4d4"}
LABELS = {"fungal map": r"$\it{A.\ flavus}$ only", "plant map": "cowpea only", "both maps": "both (shared metabolism)"}
R = 0.055
FS = 7.5

plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
                     "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5})


def draw(ax, weakest=False, key_rect=(0.63, 0.0, 0.17, 0.19), corrected=False):
    """Draw the scatter in ``ax``; the variety key goes at ``key_rect`` of its figure."""
    fig = ax.figure
    cluster = 0.2

    p = pd.read_csv(P / "analysis" / "mummichog" / "pathways.tsv", sep="\t")
    p = p[p.model.isin([PLANT, FUNGUS])]
    if corrected:
        from scipy.stats import false_discovery_control
        p["p-value"] = p.groupby(["model", "variety"])["p-value"].transform(
            lambda v: false_discovery_control(v.to_numpy(), method="bh"))
    p["nlp"] = -np.log10(p["p-value"].clip(lower=1e-4))
    p["side"] = np.where(p.model == PLANT, "plant", "fungal")

    def pick(g):
        """The plotted run."""
        g = g.sort_values("p-value")
        sig = g[g["p-value"] < ALPHA]
        return sig.iloc[-1] if weakest and len(sig) else g.iloc[0]

    best = p.groupby(["pathway", "side"]).apply(pick, include_groups=False)
    sig_varieties = p[p["p-value"] < ALPHA].groupby("pathway").variety.agg(set)

    rows = []
    for pw in sorted(set(p.pathway)):
        f = best.loc[(pw, "fungal")] if (pw, "fungal") in best.index else None
        pl = best.loc[(pw, "plant")] if (pw, "plant") in best.index else None
        fs = f is not None and (p[(p.pathway == pw) & (p.side == "fungal")]["p-value"] < ALPHA).any()
        ps = pl is not None and (p[(p.pathway == pw) & (p.side == "plant")]["p-value"] < ALPHA).any()
        cat = "neither" if not (fs or ps) else "fungal map" if pl is None else "plant map" if f is None else "both maps"
        rows.append({"pathway": pw, "x": MISSING if pl is None else pl.nlp, "y": MISSING if f is None else f.nlp,
                     "group": cat, "varieties": sig_varieties.get(pw, set())})
    d = pd.DataFrame(rows)

    lim = FLOOR + 0.25
    ax.axvspan(MISSING - 0.3, MISSING + 0.3, color="#f3f3f3", zorder=0)
    ax.axhspan(MISSING - 0.3, MISSING + 0.3, color="#f3f3f3", zorder=0)
    ax.plot([0, lim], [0, lim], color="#bbbbbb", lw=0.6, ls=":", zorder=0)
    ax.axvline(-np.log10(ALPHA), color="#999999", lw=0.6, ls="--", zorder=0)
    ax.axhline(-np.log10(ALPHA), color="#999999", lw=0.6, ls="--", zorder=0)
    ns = d[d.group == "neither"]
    ax.scatter(ns.x, ns.y, s=8, color=COLOURS["neither"], edgecolors="none", zorder=2)
    for r in d[d.group != "neither"].itertuples():
        at = fig.dpi_scale_trans + ScaledTranslation(r.x, r.y, ax.transData)
        for k, v in enumerate(VARIETIES):
            ax.add_patch(Wedge((0, 0), R, 90 - 120 * (k + 1), 90 - 120 * k, transform=at, zorder=3,
                               facecolor=PAL[v] if v in r.varieties else PALE, edgecolor="white", linewidth=0.4))
        ax.add_patch(Circle((0, 0), R, transform=at, fill=False, edgecolor="#1f1f1f", linewidth=0.6, zorder=4))
    ax.set_xlim(MISSING - 0.3, lim)
    ax.set_ylim(MISSING - 0.3, lim)
    ticks = [0, 1, 2, 3, 4]
    ax.set_xticks([MISSING] + ticks, ["not in\nmodel"] + [str(t) for t in ticks])
    ax.set_yticks([MISSING] + ticks, ["not in\nmodel"] + [str(t) for t in ticks])
    stat = "q" if corrected else "p"
    ax.set_xlabel(f"cowpea (plant control): −log$_{{10}}$ {stat}")
    ax.set_ylabel(rf"$\it{{A.\ flavus}}$: −log$_{{10}}$ {stat}")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    lab = d[d.group != "neither"].sort_values(["y", "x"], ascending=False).reset_index(drop=True)
    lab["n"] = np.arange(1, len(lab) + 1)
    xy = lab[["x", "y"]].to_numpy()
    close = (np.abs(xy[:, None, 0] - xy[None, :, 0]) < cluster) & (np.abs(xy[:, None, 1] - xy[None, :, 1]) < cluster)
    groups = np.arange(len(lab))
    for _ in range(len(lab)):
        groups = np.where(close, groups[None, :], len(lab)).min(axis=1)
    lab["cluster"] = groups
    for _, g in lab.groupby("cluster"):
        x, y = g.loc[g.y.idxmax(), "x"], g.y.max()
        label_w = 0.12 * len(", ".join(map(str, g.n)))
        crowded = ((lab.x - x).between(0.01, label_w + 0.1) & (lab.y - y).abs().lt(0.15) & ~lab.n.isin(g.n)).any()
        edge = x > lim - 0.5
        if crowded and len(g) > 3:
            offset, ha = (-5, 4), "right"
        elif edge:
            offset, ha = (5, 8), "right"
        elif crowded:
            offset, ha = (0, 8), "center"
        else:
            offset, ha = (5, 4), "left"
        ax.annotate(", ".join(map(str, g.n)), (x, y), xytext=offset, textcoords="offset points", ha=ha,
                    fontsize=FS, fontweight="bold", color=COLOURS[g.group.iloc[0]], zorder=5)
    step = 0.98 / max(len(lab) - 1, 1)
    for r in lab.itertuples():
        ax.text(1.04, 0.99 - (r.n - 1) * step, f"{r.n:>2}  {r.pathway.replace('Glycosylphosphatidylinositol (GPI)', 'GPI')}", transform=ax.transAxes, va="center", ha="left",
                fontsize=FS, color=COLOURS[r.group], fontweight="bold" if r.group == "fungal map" else "normal")

    handles = [Line2D([], [], ls="", marker="s", ms=6, mfc=COLOURS[c], mec="none", label=LABELS[c])
               for c in ["fungal map", "plant map", "both maps"]]
    handles.append(Line2D([], [], ls="", marker="o", ms=4, mfc=COLOURS["neither"], mec="none", label="not significant"))
    ax.legend(handles=handles, title="number colour: KEGG map present in", title_fontsize=FS, loc="upper left",
              bbox_to_anchor=(-0.1, -0.2), ncol=4, frameon=False, fontsize=FS, handletextpad=0.3, columnspacing=1.0)
    key = fig.add_axes(key_rect)
    key.set_aspect("equal")
    key.axis("off")
    for k, v in enumerate(VARIETIES):
        t1, t2 = 90 - 120 * (k + 1), 90 - 120 * k
        key.add_patch(Wedge((0, 0), 1, t1, t2, facecolor=PAL[v], edgecolor="white", linewidth=0.6))
        mid = np.deg2rad((t1 + t2) / 2)
        key.text(1.35 * np.cos(mid), 1.35 * np.sin(mid), v, fontsize=FS - 0.5, va="center",
                 ha="left" if np.cos(mid) > 0.1 else "right" if np.cos(mid) < -0.1 else "center")
    key.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#1f1f1f", linewidth=0.6))
    key.text(0, -2.1, "variety (pale = not significant)", ha="center", va="center", fontsize=FS - 0.5)
    key.set_xlim(-3.4, 3.4)
    key.set_ylim(-2.5, 1.5)
    return d


