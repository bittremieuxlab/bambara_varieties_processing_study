"""Figure S2: variety-specific vs shared control differences in red and brown, under malting and dehulling."""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "figures"
STEM = "figS2_specificity"
PAL = yaml.safe_load((P / "viz.yaml").read_text())["palette"]
Q, FC = 0.05, 1.0
TREATMENTS = ["malted", "dehulled"]

MM = 1 / 25.4
W, H = 90, 58
FS, FS_SMALL = 7, 6
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def rect(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


def stat(name):
    return pd.read_parquet(P / "stats" / f"{name}.parquet")


def sig(d):
    return np.sign(d.log2fc).where((d.p_adj < Q) & (d.log2fc.abs() > FC), 0)


meta = pd.read_parquet(P / "features" / "metadata.parquet")
X = pd.read_parquet(P / "features" / "feature_table.parquet")
raw = pd.read_parquet(P / "features" / "feature_table_raw.parquet")[X.columns]
group = meta.group[X.columns]
means = X.T.groupby(group).mean().T
none = (raw.isna().T.groupby(group).sum().T == 3).loc[X.index]

fits = {t: {v: stat(f"{v}_{t}_vs_control") for v in ("red", "brown")} for t in TREATMENTS}
control = stat("control_red_vs_brown")
assert np.allclose(control.log2fc, (means.brown_control - means.red_control).reindex(control.index), atol=1e-6)
differ = sig(control) != 0

sets = {}
for t in TREATMENTS:
    S = pd.DataFrame({v: sig(fits[t][v]) for v in ("red", "brown")})
    k = (S != 0).sum(axis=1)
    sets[t] = dict(S=S, specific=k == 1, shared=(k == 2) & (S.red == S.brown))

fig = plt.figure(figsize=(W * MM, H * MM))

ax = fig.add_axes(rect(14, 12, 73, 42))
for i, t in enumerate(TREATMENTS):
    a, b = sets[t]["specific"], sets[t]["shared"]
    p = fisher_exact([[(a & differ).sum(), (a & ~differ).sum()], [(b & differ).sum(), (b & ~differ).sum()]])[1]
    print(f"a {t}: specific {(a & differ).sum()}/{a.sum()}, shared {(b & differ).sum()}/{b.sum()}, p = {p:.2g}")
    tops = []
    for j, (mask, solid) in enumerate(((a, True), (b, False))):
        x, y = i * 3 + j, 100 * (mask & differ).sum() / mask.sum()
        tops.append(y)
        ax.bar(x, y, 0.82, fc=PAL[t] if solid else "white", ec=PAL[t], lw=0.75)
        ax.text(x, y + 0.6, f"{(mask & differ).sum()}/{mask.sum()}", ha="center", va="bottom", fontsize=FS_SMALL)
    y = max(tops) + 3.2
    ax.plot([i * 3, i * 3, i * 3 + 1, i * 3 + 1], [y - 0.5, y, y, y - 0.5], c="black", lw=0.5)
    ax.text(i * 3 + 0.5, y + 0.3, "p = 1" if p > 0.99 else f"p = {p:.1g}".replace("e-0", " × 10$^{-") + "}$", ha="center",
            va="bottom", fontsize=FS_SMALL)
ax.set_xticks([0, 1, 3, 4], ["specific", "shared"] * 2)
for i, t in enumerate(TREATMENTS):
    ax.text(i * 3 + 0.5, -3.7, {"malted": "Malting", "dehulled": "Dehulling"}[t], ha="center", va="top", fontsize=FS)
ax.set_ylim(0, 28)
ax.set_ylabel("features with a red vs brown\ncontrol difference (%)")
ax.tick_params(length=2, pad=1.5)

det = (~none)
others = [g for g in means.columns if g != "red_control"]
only = det.red_control & ~det[others].any(axis=1)
print("signal in one group only:", {g: int((det[g] & ~det.drop(columns=g).any(axis=1)).sum()) for g in means.columns})
spec, shrd = sets["dehulled"]["specific"], sets["dehulled"]["shared"]
floor = none.red_dehulled & none.brown_dehulled
for name, keep in (("all", pd.Series(True, index=spec.index)), ("drop no signal in either dehulled group", ~floor),
                   ("drop no signal outside red control and malted", det[[g for g in others if g != "red_malted"]].any(axis=1))):
    a, b = spec & keep, shrd & keep
    r = fisher_exact([[(a & differ).sum(), (a & ~differ).sum()], [(b & differ).sum(), (b & ~differ).sum()]])
    print(f"sensitivity, {name}: specific {(a & differ).sum()}/{a.sum()} shared {(b & differ).sum()}/{b.sum()} OR {r[0]:.2f} p {r[1]:.2g}")

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"{STEM}.{ext}", dpi=500)
print("wrote", OUT / f"{STEM}.pdf")
