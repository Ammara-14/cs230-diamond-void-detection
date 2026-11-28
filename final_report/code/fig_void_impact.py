"""Figures for the void-impact measurement. Analysis plots, not report captions."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "milestone_voids/code"))
import voidlib as vl
from inverse_common import CONDITIONS

OUT = os.path.join(ROOT, "final_report/results")
FIG = os.path.join(ROOT, "final_report/figures")
METHODS = ["dT_threshold", "dT_over_power", "sheet_inversion"]
CLAIM_R = np.array([0.75, 1.0, 2.0, 3.0])
CLAIM_F = np.array([0.13, 0.21, 0.56, 0.80])

z = np.load(OUT + "/void_labels.npz")
a = np.load(OUT + "/void_impact.npz")
uni = json.load(open(OUT + "/claude_uniform.json"))
rxi = z["radius"] / vl.HEALING_LENGTH
best = z["best_method"]


def lead(family, classical, cond):
    net = z[family][:, cond].mean(0) >= 0.5
    miss = ~z[classical][best[cond], cond].astype(bool)
    return net & miss


# headline condition: 0.5 K noise, 50 um pixels, index 2
ci = 2
sel = lead("fixed", "classical", ci)
both = (z["fixed"][:, ci].mean(0) >= 0.5) & z["classical"][best[ci], ci].astype(bool)
missed = ~(z["fixed"][:, ci].mean(0) >= 0.5) & ~z["classical"][best[ci], ci].astype(bool)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35))

# (a) uniform heating
xs, ys, yh = [], [], []
for r in uni:
    if r.get("factor") != 1000.0 or "sheet256" not in r:
        continue
    xs.append(r["r_over_xi"]); ys.append(r["sheet256"]["frac_qR"])
    if "hypre256" in r:
        yh.append((r["r_over_xi"], r["hypre256"]["frac_qR"]))
ax[0].plot(xs, [100 * v for v in ys], "o-", color="C3", ms=3.5, lw=1, label="sheet, 256")
if yh:
    ax[0].plot([p[0] for p in yh], [100 * p[1] for p in yh], "s", color="C0", ms=4, label="3-D hypre, 256")
ax[0].plot(CLAIM_R, 100 * CLAIM_F, "x", color="0.2", ms=5, label="thin-sheet estimate")
ax[0].set_xlabel("void radius / healing length")
ax[0].set_ylabel("% of q R_void at the centre")
ax[0].set_title("(a) uniform heating, 1 W/mm$^2$")
ax[0].set_xlim(0.3, 3.2); ax[0].set_ylim(0, 100)
ax[0].legend(frameon=False, fontsize=6)

# (b) local rise vs power, headline lead set
ax[1].scatter(z["p_mean"][~sel], a["mar_local"][~sel], s=4, c="0.75", linewidths=0, label="other voids")
ax[1].scatter(z["p_mean"][sel], a["mar_local"][sel], s=8, c="C3", linewidths=0, label="found only by U-Net")
ax[1].set_xscale("log"); ax[1].set_xlim(0.08, 20); ax[1].set_ylim(-0.5, 40)
ax[1].axhline(1, color="0.5", lw=0.4); ax[1].axhline(5, color="0.5", lw=0.4, ls="--")
ax[1].set_xlabel("mean power over the void [W/mm$^2$]")
ax[1].set_ylabel("marginal rise at centre [K]")
ax[1].set_title("(b) 0.5 K noise, 50 $\\mu$m")
ax[1].legend(frameon=False, fontsize=6, loc="upper left")

# (c) cumulative share
def cdf(v, grid):
    v = v[np.isfinite(v)]
    return np.array([(v <= g).mean() if len(v) else np.nan for g in grid])

grid = np.linspace(0, 20, 200)
ax[2].plot(grid, 100 * cdf(a["mar_local"][sel], grid), color="C3", lw=1.2, label="local, U-Net only")
ax[2].plot(grid, 100 * cdf(a["mar_peak"][sel], grid), color="C3", lw=1.2, ls="--", label="peak, U-Net only")
ax[2].plot(grid, 100 * cdf(a["mar_local"], grid), color="0.4", lw=0.8, label="local, all voids")
ax[2].plot(grid, 100 * cdf(a["mar_peak"], grid), color="0.4", lw=0.8, ls="--", label="peak, all voids")
ax[2].set_xlim(0, 20); ax[2].set_ylim(0, 100)
ax[2].set_xlabel("temperature rise [K]")
ax[2].set_ylabel("share of voids at or below")
ax[2].set_title("(c) cumulative")
ax[2].legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(FIG + "/void_impact.pdf")
fig.savefig(FIG + "/void_impact.png", dpi=160)
print("wrote", FIG + "/void_impact.pdf")
print("headline lead", int(sel.sum()), "both", int(both.sum()), "missed by both", int(missed.sum()))
