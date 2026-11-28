"""Figures for the inverse task (one compact row for a 3-page report, and a two-sample variant).

Panels: power map, measured surface temperature (0.5 K noise, 50 um pixels), true void mask, best
threshold baseline, U-Net (seed 0, all-conditions network), and the share of voids found against
void size for both methods. In the mask panels: grey = correctly flagged, red = missed, blue = false alarm.

    python fig_inverse_milestone.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import voidlib as vl
from metrics import load, TEST
from inverse_common import fixed_measurement, classical_statistic, diamond_top, load_unet

NOISE, FACTOR = 0.5, 1
KEY = f"noise{NOISE:g}_x{FACTOR}"
R = "../results/followup/"
plt.rcParams.update({"font.size": 6, "axes.titlesize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.5, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
d = load()
P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
cl = json.load(open(R + "inverse_classical.json"))[KEY]
best = max(("dT_threshold", "dT_over_power"), key=lambda m: cl[m]["iou"])
Tm = fixed_measurement(T, NOISE, FACTOR, "test")
pred_c = classical_statistic(best, Tm, P, T0, diamond_top(P), cl[best]["smooth_px"], 0) > cl[best]["threshold"]
pred_u = load_unet(R + "model_inverse_mixed_seed0.pt")(Tm, P, T0)
true = V > 0.5
iou = lambda p: np.array([(p[j] & true[j]).sum() / max((p[j] | true[j]).sum(), 1) for j in range(len(true))])
iu, ic = iou(pred_u), iou(pred_c)
# samples with several voids whose scores are close to the test-set medians of both methods
ok = (d["n_voids"][TEST] >= 5) & (d["n_voids"][TEST] <= 9)
score = np.abs(iu - np.median(iu[true.any((1, 2))])) + np.abs(ic - np.median(ic[true.any((1, 2))]))
pick = [int(j) for j in np.argsort(np.where(ok, score, 9))[:2]]
print("samples", [TEST.start + j for j in pick], "IoU U-Net", iu[pick].round(3), "threshold", ic[pick].round(3),
      "| test medians", np.median(iu[true.any((1, 2))]).round(3), np.median(ic[true.any((1, 2))]).round(3))

cmap = ListedColormap(["white", "0.35", "#d62728", "#1f77b4"])                  # none, hit, missed, false alarm
code = lambda p, t: np.where(p & t, 1, np.where(t & ~p, 2, np.where(p & ~t, 3, 0)))
ext = [0, vl.L * 1e3, 0, vl.L * 1e3]
runs = [json.load(open(R + f"inverse_unet_mixed_seed{s}.json"))["test"][KEY]["detection_by_radius_in_healing_lengths"] for s in range(4)]
bins = list(runs[0]); mid = [0.6, 0.875, 1.25, 1.75, 2.3]


def row(ax, j, titles):
    items = [(P[j] / 1e6, "inferno", "power [W/mm$^2$]"), (Tm[j], "magma", "measured rise [K]")]
    for a, (F, cm, ti) in zip(ax[:2], items):
        im = a.imshow(F.T, origin="lower", extent=ext, cmap=cm)
        cb = plt.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
        if titles:
            a.set_title(ti)
    for a, F, ti in ((ax[2], code(true[j], true[j]), "true voids"), (ax[3], code(pred_c[j], true[j]), f"threshold, IoU {ic[j]:.2f}"),
                     (ax[4], code(pred_u[j], true[j]), f"U-Net, IoU {iu[j]:.2f}")):
        a.imshow(F.T, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        a.set_title(ti)
    for a in ax[:5]:
        a.set_xticks([]); a.set_yticks([])


def detection(a):
    a.plot(mid, [cl[best]["detection_by_radius_in_healing_lengths"][b]["rate"] for b in bins], "o-", color="C0", ms=2.5, lw=1, label="threshold")
    a.plot(mid, [np.mean([r[b]["rate"] for r in runs]) for b in bins], "s-", color="C3", ms=2.5, lw=1, label="U-Net (4 seeds)")
    a.fill_between(mid, [min(r[b]["rate"] for r in runs) for b in bins], [max(r[b]["rate"] for r in runs) for b in bins], color="C3", alpha=0.25, lw=0)
    a.set_xlabel("radius / healing length", labelpad=1, fontsize=5.5); a.set_xlim(0.5, 2.45); a.set_title("share of voids found"); a.set_ylim(0, 1.05)
    a.tick_params(labelsize=5.5, length=2, pad=1); a.legend(loc="lower right", frameon=False, handlelength=1.2, borderaxespad=0.1, fontsize=5, handletextpad=0.4)


fig, ax = plt.subplots(1, 6, figsize=(7.0, 1.15), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1, 1, 1, 1.6], wspace=0.38))
row(ax, pick[0], True); detection(ax[5])
fig.savefig("../figures/fig_inverse_milestone.pdf"); fig.savefig("../figures/fig_inverse_milestone.png"); plt.close(fig)

fig, ax = plt.subplots(2, 6, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1, 1, 1, 1.6], wspace=0.38, hspace=0.6))
row(ax[0], pick[0], True); row(ax[1], pick[1], False); detection(ax[0, 5])
x = np.arange(9); clall = json.load(open(R + "inverse_classical.json")); rb = json.load(open(R + "inverse_robustness.json"))["in_distribution"]
a = ax[1, 5]
a.bar(x - 0.2, [rb[k]["best_classical"] for k in rb], 0.4, color="C0", label="best baseline")
a.bar(x + 0.2, [np.mean(rb[k]["unet"]) for k in rb], 0.4, color="C3", label="U-Net")
a.set_xticks(x); a.set_xticklabels([f"{k[5:].split('_x')[0]}\n{50 * int(k.split('_x')[1])}" for k in rb], fontsize=3.8)
a.set_ylim(0.5, 1.0); a.set_title("IoU: baseline, U-Net"); a.set_xlabel("noise [K] over pixel [um]", labelpad=1, fontsize=5.5); a.tick_params(axis="y", labelsize=5.5, length=2, pad=1); a.tick_params(axis="x", length=0, pad=1)
fig.savefig("../figures/fig_inverse_milestone_2rows.pdf"); fig.savefig("../figures/fig_inverse_milestone_2rows.png"); plt.close(fig)
print("figures written; baseline method:", best)
