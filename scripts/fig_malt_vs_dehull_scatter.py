"""Figure 3a-c: malting vs dehulling, feature by feature."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
Q, FC = 0.05, 1.0
VARIETIES = ["red", "brown"]
FS, FS_SMALL = 7, 6
GREY = "#cfcfcf"
LIGHT = {"malted": "#9aaa94", "dehulled": "#dcef8c"}
LABELS = {1631: ("aflatoxin B1", -40, 6), 2253: ("α-cyclopiazonic acid", 50, 4),
          2020: ("O-methylsterigmatocystin", -50, 4), 2905: ("lyso-PE 18:1", -36, 4),
          1046: ("daidzin", -30, 8), 761: ("daidzein diglucoside", -34, 14),
          1511: ("naringenin", -6, 34), 1899: ("5-deoxykievitone", 22, -16),
          2001: ("abyssinone II", 14, -20), 1437: ("dihydrodaidzein", 24, 6),
          522: ("catechin", 16, -10), 500: ("procyanidin B2", 12, -16)}


def blocked_test() -> pd.DataFrame:
    """PROTOTYPE, not in metabproject."""
    meta = pd.read_parquet(P / "features/metadata.parquet")
    X = pd.read_parquet(P / "features/feature_table.parquet")
    m = meta[meta.variety.isin(VARIETIES) & meta.treatment.isin(["dehulled", "malted"])]
    design = np.column_stack([np.ones(len(m)), (m.treatment == "malted").astype(float),
                              (m.variety == "brown").astype(float)])
    Y = X[m.index].to_numpy(dtype=float).T
    xtx_inv = np.linalg.inv(design.T @ design)
    beta = xtx_inv @ design.T @ Y
    resid = Y - design @ beta
    df = len(m) - design.shape[1]
    se = np.sqrt((resid ** 2).sum(axis=0) / df * xtx_inv[1, 1])
    t = beta[1] / se
    p = 2 * stats.t.sf(np.abs(t), df)
    return pd.DataFrame({"log2fc": beta[1], "t": t, "p_value": p,
                         "p_adj": stats.false_discovery_control(p, method="bh")}, index=X.index)


def load(blocked: bool = False, agree: bool = False) -> pd.DataFrame:
    table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
    groups = pd.read_csv(P / "analysis/feature_groups.tsv", sep="\t", index_col=0)
    st = {p.stem: pd.read_parquet(p) for p in (P / "stats").glob("*.parquet")}
    d = pd.DataFrame({
        "x": np.mean([st[f"{v}_dehulled_vs_control"].log2fc for v in VARIETIES], axis=0),
        "y": np.mean([st[f"{v}_malted_vs_control"].log2fc for v in VARIETIES], axis=0),
    }, index=st["red_malted_vs_control"].index)
    d["side"] = "other"
    if blocked:
        b = blocked_test().reindex(d.index)
        sig = np.sign(b.log2fc).where((b.p_adj < Q) & (b.log2fc.abs() > FC), 0)
        d.loc[(sig == 1).to_numpy(), "side"] = "higher in malt"
        d.loc[(sig == -1).to_numpy(), "side"] = "higher in dehulled"
    else:
        md = [st[f"{v}_malted_vs_dehulled"] for v in VARIETIES]
        sig = [np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0) for s in md]
        big = [np.sign(s.log2fc).where(s.log2fc.abs() > FC, 0) for s in md]
        for k, word in ((1, "malt"), (-1, "dehulled")):
            one = ((sig[0] == k) & (big[1] == k)) | ((sig[1] == k) & (big[0] == k))
            d.loc[one.reindex(d.index).fillna(False).to_numpy(), "side"] = f"higher in {word}, one variety"
            both = (sig[0] == k) & (sig[1] == k)
            d.loc[both.reindex(d.index).fillna(False).to_numpy(), "side"] = f"higher in {word}"
    keep = groups.representative.reindex(d.index).fillna(True).astype(bool) & \
        ~table.isf_confident.reindex(d.index).fillna(False).astype(bool)
    if agree:
        cls = [np.sign(st[f"{v}_malted_vs_dehulled"].log2fc).where(st[f"{v}_malted_vs_dehulled"].log2fc.abs() > FC, 0)
               .reindex(d.index) for v in VARIETIES]
        keep &= (cls[0] == cls[1])
    return d[keep].dropna(subset=["x", "y"])


def load_variety(v: str) -> pd.DataFrame:
    """One variety on its own."""
    table = pd.read_csv(P / "analysis/cytoscape_node_table.tsv", sep="\t", index_col=0)
    groups = pd.read_csv(P / "analysis/feature_groups.tsv", sep="\t", index_col=0)
    other = [o for o in VARIETIES if o != v][0]
    st = {p.stem: pd.read_parquet(p) for p in (P / "stats").glob(f"*.parquet")}
    d = pd.DataFrame({"x": st[f"{v}_dehulled_vs_control"].log2fc, "y": st[f"{v}_malted_vs_control"].log2fc})
    md, mo = st[f"{v}_malted_vs_dehulled"], st[f"{other}_malted_vs_dehulled"]
    sig = np.sign(md.log2fc).where((md.p_adj < Q) & (md.log2fc.abs() > FC), 0).reindex(d.index)
    cls_o = np.sign(mo.log2fc).where(mo.log2fc.abs() > FC, 0).reindex(d.index)
    d["side"] = "other"
    d.loc[((sig != 0) & (sig != cls_o)).to_numpy(), "side"] = f"{v} only"
    d.loc[((sig == 1) & (cls_o == 1)).to_numpy(), "side"] = "higher in malt"
    d.loc[((sig == -1) & (cls_o == -1)).to_numpy(), "side"] = "higher in dehulled"
    keep = groups.representative.reindex(d.index).fillna(True).astype(bool) & \
        ~table.isf_confident.reindex(d.index).fillna(False).astype(bool)
    return d[keep].dropna(subset=["x", "y"])


def draw(ax, d=None, labels=LABELS, lim=None, legend=True, focus=None):
    """``focus``."""
    d = load() if d is None else d
    lim = lim or np.ceil(np.abs(d[["x", "y"]]).to_numpy().max()) + 0.5
    ax.plot([-lim, lim], [-lim, lim], ls="--", c="#8a8a8a", lw=0.5, zorder=0)
    ax.axhline(0, c="#bdbdbd", lw=0.4, zorder=0)
    ax.axvline(0, c="#bdbdbd", lw=0.4, zorder=0)
    other = d[d.side == "other"]
    ax.scatter(other.x, other.y, s=3, c=GREY, lw=0, rasterized=True, zorder=1)
    for side, colour, edge, z in ([("higher in malt", PAL["malted"], "none", 3),
                                  ("higher in malt, one variety", LIGHT["malted"], "none", 2),
                                  ("higher in dehulled", PAL["dehulled"], "#4d5c00", 3),
                                  ("higher in dehulled, one variety", LIGHT["dehulled"], "#a9b86a", 2)]
                                  + [(f"{v} only", PAL[v], "none", 2) for v in VARIETIES]):
        s = d[d.side == side]
        if s.empty:
            continue
        alpha = 1 if focus in (None, side) else 0.3
        ax.scatter(s.x, s.y, s=7, c=colour, edgecolors=edge, linewidths=0.3, zorder=4 if side == focus else z,
                   alpha=alpha, label=f"{side.replace(' only', '-specific')} ({len(s)})", rasterized=True)
    for f, (text, dx, dy) in labels.items():
        if f in d.index:
            ax.scatter(d.at[f, "x"], d.at[f, "y"], s=12, facecolors="none", edgecolors="black", lw=0.5, zorder=3)
            ax.annotate(text, (d.at[f, "x"], d.at[f, "y"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=FS_SMALL, ha="center", va="center", zorder=4,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="black", shrinkA=0, shrinkB=2))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("log$_2$FC dehulled / control")
    ax.set_ylabel("log$_2$FC malted / control")
    ax.tick_params(length=2, labelsize=FS_SMALL)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        ax.legend(loc="lower right", fontsize=FS_SMALL, frameon=False, handletextpad=0.2, borderaxespad=0.2,
                  markerscale=1.4)
    return d


