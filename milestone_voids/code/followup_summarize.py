"""Tables (results/followup/followup_tables.md) and one figure for the follow-up checks."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "../results/followup/"
lines = []
out = lambda s="": (lines.append(s), print(s))
J = lambda f: json.load(open(R + f))

out("## Check 1: 2-D silicon-sheet shortcut against the 3-D hypre solve on finer grids\n")
for key in (256, 512):
    c = J(f"shortcut_fine_grids_{key}.json")
    out(f"\n{c['n_samples']} test samples, finest grid {key}; silicon is {c['si_thickness_um']:.0f} um thick:\n")
    out("| grid | pixel [um] | 2-D vs 3-D on the same grid: peak MAE [K] | max [K] | 3-D vs finest 3-D: peak MAE [K] | 2-D vs finest 3-D: peak MAE [K] | 3-D hypre [s] | 2-D direct [s] |")
    out("|---|---|---|---|---|---|---|---|")
    for g, o in c["grids"].items():
        out(f"| {g} | {o['pixel_um']:.2f} | {o['shortcut_peak_mae_K']:.3f} | {o['shortcut_peak_max_K']:.3f} | {o['peak_err_3d_vs_finest_3d_mae_K']:.3f} | "
            f"{o['peak_err_2d_vs_finest_3d_mae_K']:.3f} | {o['secs_3d_hypre']:.2f} | {o['secs_2d_direct']:.2f} |")

out("\n## Check 2: grid error for other void resistances (20 test samples, error against the 256 grid of the same resistance)\n")
c = J("refinement_vs_void_resistance.json")
out("| void resistance / bond | healing length [um] | mean void penalty [K] | pixel 200 um | 100 um | 50 um | 25 um |"); out("|---|---|---|---|---|---|---|")
for k, o in c.items():
    out(f"| {k} | {o['healing_length_um']:.0f} | {o['mean_penalty_K']:.2f} | " +
        " | ".join(f"{g['peak_err_mean_abs_K']:.2f} K, {g['rel_to_mean_penalty']:.1%}, {g['cells_per_healing_length']:.1f} cells" for g in o["grids"].values()) + " |")
out("\nEach cell: mean absolute peak error, the same as a share of the mean void penalty, and cells per healing length.")

out("\n## Check 3: solvers for the 2-D sheet system (3 test samples, tolerance 1e-8)\n")
c = J("sheet_solver_scaling.json")
out("| grid | unknowns | Jacobi-CG iterations | Jacobi-CG [s] | hypre PCG+AMG iterations | hypre [s] |"); out("|---|---|---|---|---|---|")
for g, o in c.items():
    out(f"| {g} | {o['unknowns']:,} | {min(o['jacobi_cg_its'])}-{max(o['jacobi_cg_its'])} | {o['jacobi_cg_secs']:.2f} | {min(o['hypre_its'])}-{max(o['hypre_its'])} | {o['hypre_secs']:.2f} |")

out("\n## Check 4: inverse problem, void mask from a degraded surface-temperature map (300 test samples)\n")
cl = J("inverse_classical.json")
nets = {f.split("inverse_unet_")[-1][:-5]: json.load(open(f)) for f in sorted(glob.glob(R + "inverse_unet_*.json"))}
mixed = next((r for t, r in nets.items() if t.startswith("mixed")), None)
spec = {k: r["test"][k] for t, r in nets.items() if not t.startswith("mixed") for k in r["test"]}
names = dict(dT_threshold="threshold on excess temperature", dT_over_power="threshold on excess / local power", sheet_inversion="sheet-equation inversion")
out("Pooled IoU of the predicted void mask (measurement noise per camera pixel, camera pixel = 50 um x factor):\n")
out("| noise [K] | pixel factor | " + " | ".join(names.values()) + " | U-Net, one network for all conditions | U-Net trained for this condition |"); out("|---|---|---|---|---|---|---|")
for k in cl:
    nz, f = k.replace("noise", "").split("_x")
    out(f"| {nz} | {f} | " + " | ".join(f"{cl[k][m]['iou']:.3f}" for m in names) + f" | {mixed['test'][k]['iou']:.3f} | " + (f"{spec[k]['iou']:.3f}" if k in spec else "not run") + " |")
bins = list(next(iter(cl.values()))["dT_threshold"]["detection_by_radius_in_healing_lengths"])
nb = [next(iter(cl.values()))["dT_threshold"]["detection_by_radius_in_healing_lengths"][b]["n"] for b in bins]
out("\nShare of void discs found (at least half of the disc's cells flagged), by disc radius in healing lengths:\n")
out("| noise [K] | pixel factor | method | " + " | ".join(f"r/xi {b} (n={n})" for b, n in zip(bins, nb)) + " | all | false-alarm pixel share, void-free samples |")
out("|---|---|---|" + "---|" * (len(bins) + 2))
for k in ("noise0_x1", "noise0.1_x1", "noise0.5_x1", "noise0.1_x2", "noise0.5_x4"):
    nz, f = k.replace("noise", "").split("_x")
    best = max(("dT_threshold", "dT_over_power", "sheet_inversion"), key=lambda m: cl[k][m]["iou"])
    for nm, r in ((f"best classical ({names[best]})", cl[k][best]), ("U-Net, all conditions", mixed["test"][k])) + ((("U-Net, this condition", spec[k]),) if k in spec else ()):
        dd = r["detection_by_radius_in_healing_lengths"]
        out(f"| {nz} | {f} | {nm} | " + " | ".join(f"{dd[b]['rate']:.2f}" for b in bins) + f" | {r['detection_rate_all']:.2f} | {r['false_alarm_pixel_share_in_void_free_samples']:.4f} |")
out(f"\nU-Net: {mixed['params']:,} parameters, {mixed['steps']} steps, {mixed['train_secs'] / 60:.0f} min on one core, best epoch {mixed['best_epoch']}. "
    "Classical methods: smoothing width and threshold chosen on the validation samples.")
open(R + "followup_tables.md", "w").write("\n".join(lines) + "\n")

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "figure.dpi": 150, "savefig.bbox": "tight"})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
x = np.arange(len(cl)); w = 0.2
best_cl = [max(cl[k][m]["iou"] for m in ("dT_threshold", "dT_over_power")) for k in cl]
ax[0].bar(x - 1.5 * w, best_cl, w, label="best threshold method", color="C0")
ax[0].bar(x - 0.5 * w, [cl[k]["sheet_inversion"]["iou"] for k in cl], w, label="sheet-equation inversion", color="C2")
ax[0].bar(x + 0.5 * w, [mixed["test"][k]["iou"] for k in cl], w, label="U-Net, one network", color="C3")
ax[0].bar([x[i] + 1.5 * w for i, k in enumerate(cl) if k in spec], [spec[k]["iou"] for k in cl if k in spec], w, label="U-Net, this condition only", color="C1")
ax[0].set_xticks(x); ax[0].set_xticklabels([k.replace("noise", "").replace("_x", " K\n") + " um" if False else
                                             f"{k.replace('noise', '').split('_x')[0]} K\n{50 * int(k.split('_x')[1])} um" for k in cl])
ax[0].set_ylabel("IoU of void mask, test set"); ax[0].set_xlabel("measurement noise and camera pixel"); ax[0].set_title("(a) void-mask overlap"); ax[0].set_ylim(0, 1.25); ax[0].set_yticks(np.arange(0, 1.01, 0.2)); ax[0].legend(loc="upper center", ncol=4)
mid = [0.6, 0.875, 1.25, 1.75, 2.3]
for k, ls in (("noise0.1_x1", "-"), ("noise0.5_x1", "--"), ("noise0.5_x4", ":")):
    best = max(("dT_threshold", "dT_over_power"), key=lambda m: cl[k][m]["iou"])
    nz, f = k.replace("noise", "").split("_x"); lab = f"{nz} K, {50 * int(f)} um"
    ax[1].plot(mid, [cl[k][best]["detection_by_radius_in_healing_lengths"][b]["rate"] for b in bins], "o" + ls, color="C0", ms=3, label=f"threshold, {lab}")
    ax[1].plot(mid, [mixed["test"][k]["detection_by_radius_in_healing_lengths"][b]["rate"] for b in bins], "s" + ls, color="C3", ms=3, label=f"U-Net, {lab}")
ax[1].set_xlabel("void radius / healing length"); ax[1].set_ylabel("share of voids found"); ax[1].set_title("(b) detection against void size"); ax[1].legend(loc="lower right")
fig.tight_layout(); fig.savefig("../figures/fig_followup_inverse.pdf"); fig.savefig("../figures/fig_followup_inverse.png")
print("figure written")
