"""Figure S3: every changed annotated feature as mean log2 abundance per group, by NPC superclass and class."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
STEM = "figS3_npc_classes"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
Q, FC = 0.05, 1.0
VMIN, VMAX = -4, 13
MIN_SUPER, MIN_CLASS = 8, 3
FS, FS_SMALL = 7, 6
COLS = [("control", "red"), ("control", "cream"), ("control", "brown"), ("dehulled", "red"), ("dehulled", "brown"),
        ("malted", "red"), ("malted", "cream"), ("malted", "brown")]
LEFT = ["Flavonoids", "Isoflavonoids", "Other superclasses"]

MM = 1 / 25.4
W, H = 190, 236
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def rect(x, y, w, h):
    """Axes rectangle from mm (origin bottom left of the page)."""
    return [x / W, y / H, w / W, h / H]


meta = pd.read_parquet(P / "features" / "metadata.parquet")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
raw = pd.read_parquet(P / "features" / "feature_table_raw.parquet")
ann = pd.read_parquet(P / "annotations" / "merged.parquet")
fg = pd.read_csv(P / "analysis" / "feature_groups.tsv", sep="\t")
reps = set(fg.loc[fg.representative, "feature_id"])
d = ann[ann.index.isin(reps) & ann.index.isin(X.index) & ann.npc_pathway.notna()][["npc_pathway", "npc_superclass", "npc_class"]]
d = d.apply(lambda c: c.str.split("|").str[0])


def call(treatment, varieties):
    """+1 / -1 if significant in the same direction in a majority of varieties, else 0."""
    sig = pd.concat([np.sign(s.log2fc).where((s.p_adj < Q) & (s.log2fc.abs() > FC), 0)
                     for s in (pd.read_parquet(P / "stats" / f"{v}_{treatment}_vs_control.parquet").reindex(d.index)
                               for v in varieties)], axis=1)
    m = sig.mean(axis=1)
    return np.sign(m).where(m.abs() > 0.5, 0), sig


(dD, sD), (dM, sM) = call("dehulled", ["red", "brown"]), call("malted", ["red", "cream", "brown"])
against = (((sD == -dM.to_numpy()[:, None]).any(axis=1) & (dM != 0) & (dD == 0))
           | ((sM == -dD.to_numpy()[:, None]).any(axis=1) & (dD != 0) & (dM == 0)))
d["D"], d["M"] = dD, dM
d = d[((d.D != 0) | (d.M != 0)) & (d.D * d.M >= 0) & ~against & d.npc_superclass.notna()].copy()

grp = {(t, v): meta.index[(meta.treatment == t) & (meta.variety == v)] for t, v in COLS}
lfc = pd.DataFrame({(t, v): pd.read_parquet(P / "stats" / f"{v}_{t}_vs_control.parquet").log2fc.reindex(d.index)
                    for t, v in COLS if t != "control"})
L = pd.DataFrame({c: X.loc[d.index, grp[c]].mean(axis=1) for c in COLS})
absent = pd.DataFrame({c: raw.loc[d.index, grp[c]].isna().all(axis=1) for c in COLS})
treated = lfc.mean(axis=1)

n_super = d.npc_superclass.value_counts()
d["super"] = d.npc_superclass.where(d.npc_superclass.map(n_super) >= MIN_SUPER, "Other superclasses")
d["cls"] = d.npc_class.fillna("other / unassigned")
n_cls = d.groupby(["super", "cls"]).size()
small = d.apply(lambda r: n_cls[r["super"], r.cls] < MIN_CLASS, axis=1)
d.loc[small, "cls"] = "other / unassigned"
pooled = d["super"] == "Other superclasses"
d.loc[pooled, "cls"] = d.loc[pooled, "npc_superclass"].where(d.loc[pooled, "npc_superclass"].map(n_super) >= 2,
                                                             "single-feature superclasses")


def layout(supers):
    """Slots top to bottom."""
    slots, spans = [], []
    for s in supers:
        slots += [("gap", s), ("title", s)]
        sub = d[d["super"] == s]
        order = sub.groupby("cls").size().sort_values(ascending=False).index.tolist()
        for last in ("other / unassigned", "single-feature superclasses"):
            if last in order:
                order.remove(last); order.append(last)
        for c in order:
            ids = treated[sub.index[sub.cls == c]].sort_values(ascending=False).index.tolist()
            spans.append((c, len(slots), len(slots) + len(ids)))
            slots += [("feature", f) for f in ids]
    return slots, spans


def heat(x0, top, row_h, supers):
    slots, spans = layout(supers)
    h = row_h * (len(slots) - 1)
    ax = fig.add_axes(rect(x0, top - h, 3.6 * len(COLS), h))
    slots, spans = slots[1:], [(c, a - 1, b - 1) for c, a, b in spans]
    ids = [it if k == "feature" else None for k, it in slots]
    M = np.array([L.loc[f].to_numpy() if f is not None else np.full(len(COLS), np.nan) for f in ids])
    for i, f in enumerate(ids):
        if f is not None:
            M[i][absent.loc[f, COLS].to_numpy()] = np.nan
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap="RdBu_r", vmin=VMIN, vmax=VMAX, interpolation="nearest")
    for i, f in enumerate(ids):
        if f is None:
            continue
        for j, c in enumerate(COLS):
            if absent.at[f, c]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="//////", ec="#9a9a9a", lw=0))
    for x in (2.5, 4.5):
        ax.axvline(x, c="white", lw=2.5)
    for i, (k, it) in enumerate(slots):
        if k == "title":
            n = (d["super"] == it).sum()
            ax.add_patch(plt.Rectangle((-0.5, i - 1.5), len(COLS), 2, color="white", zorder=2))
            ax.text(len(COLS) - 0.5, i - 0.3, f"{it} ({n})", ha="right", va="center", fontsize=FS_SMALL,
                    fontweight="bold", clip_on=False, zorder=3)
    for c, a, b in spans:
        if a and slots[a - 1][0] == "feature":
            ax.axhline(a - 0.5, c="white", lw=0.6)
        ax.plot([-0.9, -0.9], [a - 0.35, b - 0.65], c="black", lw=0.4, clip_on=False)
        ax.text(-1.2, (a + b - 1) / 2, f"{c} ({b - a})", ha="right", va="center", fontsize=FS_SMALL)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    y0 = len(slots) - 0.5 + 0.4 / row_h * 0.6
    for x, (t, v) in enumerate(COLS):
        ax.add_patch(plt.Rectangle((x - 0.4, y0), 0.8, 1.6 / row_h, fc=PAL[v], ec="black", lw=0.3, clip_on=False))
    for x, t in [(1, "control"), (3.5, "dehulled"), (6, "malted")]:
        ax.text(x, y0 + 2.2 / row_h, t, ha="center", va="top", fontsize=FS_SMALL)
    return im, top - h


fig = plt.figure(figsize=(W * MM, H * MM))
rest = [s for s in d["super"].value_counts().index if s not in LEFT]
ROW = 1.32
im, _ = heat(54, H - 4, ROW, LEFT)
_, bottom_right = heat(150, H - 4, ROW, rest)
cax = fig.add_axes(rect(150, bottom_right - 14, 28.8, 2))
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-4, 0, 4, 8, 12])
cb.outline.set_linewidth(0.4)
cax.tick_params(labelsize=FS_SMALL, length=1.5, width=0.4, pad=1)
cb.set_label("mean log$_2$ abundance\n(hatched = not detected)", fontsize=FS_SMALL, labelpad=1)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=500)
print("wrote", OUT / f"{STEM}.pdf", "|", len(d), "features |", d["super"].nunique(), "blocks |",
      d.npc_superclass.nunique(), "superclasses")
