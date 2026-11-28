"""Collect all results into tables (results/summary_tables.md, results/summary.json) and figures (figures/)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import voidlib as vl
from metrics import load, metrics, TRAIN, VAL, TEST, band_masks

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "figure.dpi": 150, "savefig.bbox": "tight"})
d = load()
P, V, T, T0 = d["P"], d["V"], d["T"], d["T_perfect"]
runs = {f.split("train_")[-1][:-5]: json.load(open(f)) for f in sorted(glob.glob("../results/train_*.json"))}
base = json.load(open("../results/baselines.json"))
conv = {k: json.load(open(f"../results/convergence_{k}.json")) for k in (256, 512)}
FFT_MS = base["perfect_bond"]["ms_per_map"]                      # the residual network needs the perfect-bond solve as input
lines = []
out = lambda s="": (lines.append(s), print(s))

# ------------------------------------------------------------------ dataset
pen = T.max((1, 2)) - T0.max((1, 2))
ds = dict(samples=len(T), split=dict(train=1800, val=300, test=300), grid=vl.N, pixel_um=vl.L / vl.N * 1e6, tile_mm=vl.L * 1e3,
          void_factor=vl.VOID_FACTOR, void_radius_um=[r * 1e6 for r in vl.VOID_RADIUS], void_area_fraction=list(vl.VOID_AREA_FRACTION),
          healing_length_um=vl.HEALING_LENGTH * 1e6, share_without_voids=float((d["n_voids"] == 0).mean()),
          voids_per_sample_mean=float(d["n_voids"].mean()), void_area_mean=float(V.mean()),
          tile_power_W=[float((P.mean((1, 2)) * vl.L ** 2).min()), float((P.mean((1, 2)) * vl.L ** 2).max())],
          peak_flux_W_mm2_median=float(np.median(P.max((1, 2))) / 1e6),
          peak_rise_K=dict(conventional_si=float(d["si_peak"].mean()), diamond_perfect_bond=float(T0.max((1, 2)).mean()),
                           diamond_with_voids=float(T.max((1, 2)).mean())),
          void_penalty_K=dict(zip(["p5", "p25", "median", "p75", "p95", "max"], np.percentile(pen, [5, 25, 50, 75, 95, 100]).round(2).tolist())),
          share_voided_diamond_hotter_than_conventional=float((T.max((1, 2)) > d["si_peak"]).mean()),
          hypre=dict(iterations=[int(d["amg_its"].min()), int(d["amg_its"].max())], secs_per_sample=float(d["solve_s"].mean())))
out("## Dataset\n"); out("| quantity | value |"); out("|---|---|")
for k, v in [("samples (train / val / test)", "2,400 (1,800 / 300 / 300)"), ("grid, pixel, tile", f"{vl.N} x {vl.N}, {ds['pixel_um']:.0f} um, {ds['tile_mm']:.1f} mm"),
             ("void resistance", f"{vl.VOID_FACTOR:g} x bond = {vl.VOID_FACTOR * vl.R_BOND * 1e6:g} mm2K/W"),
             ("void radius", f"{ds['void_radius_um'][0]:.0f}-{ds['void_radius_um'][1]:.0f} um (healing length {ds['healing_length_um']:.0f} um)"),
             ("void area fraction, mean", f"{ds['void_area_mean']:.3f}"), ("samples without voids", f"{ds['share_without_voids']:.1%}"),
             ("mean peak rise: conventional Si / diamond perfect bond / diamond with voids [K]",
              " / ".join(f"{v:.1f}" for v in ds["peak_rise_K"].values())),
             ("void penalty on the peak [K]: p5 / median / p95 / max", " / ".join(f"{ds['void_penalty_K'][k]:.1f}" for k in ("p5", "median", "p95", "max"))),
             ("samples where the voided diamond stack peaks above the conventional stack", f"{ds['share_voided_diamond_hotter_than_conventional']:.1%}"),
             ("hypre PCG+AMG", f"{ds['hypre']['iterations'][0]}-{ds['hypre']['iterations'][1]} iterations, {ds['hypre']['secs_per_sample']:.3f} s/sample, 40,960 unknowns")]:
    out(f"| {k} | {v} |")

# ------------------------------------------------------------------ main table
out("\n## Test set (300 samples): error against the 64 x 64 reference\n")
out("| method | training maps | ms/map (1 CPU thread) | peak MAE [K] | peak bias [K] | peak p90 [K] | peak max [K] | rel. L2 of fluctuation |")
out("|---|---|---|---|---|---|---|---|")
row = lambda name, ntr, ms, r: out(f"| {name} | {ntr} | {ms:.1f} | {r['peak_mae_K']:.3f} | {r['peak_bias_K']:+.3f} | {r['peak_p90_K']:.3f} | {r['peak_max_K']:.2f} | {r['relL2_fluct_median']:.3f} |")
names = dict(perfect_bond="ignore voids (perfect-bond FFT solve)", effective_medium="uniform bond with averaged conductance",
             pointwise_series="perfect bond + local flux x extra resistance", si_sheet_cg="2-D silicon-sheet model (Jacobi-CG)",
             fft_pcg_1="FFT-PCG, 1 iteration", fft_pcg_3="FFT-PCG, 3 iterations", fft_pcg_10="FFT-PCG, 10 iterations",
             fft_pcg_20="FFT-PCG, 20 iterations", fft_pcg_30="FFT-PCG, 30 iterations")
for k, nm in names.items():
    row(nm, 0, base[k]["ms_per_map"], base[k])
cost = {}
for tag, r in runs.items():
    cost[tag] = r["infer_ms_per_map_cpu_1thread"] + (FFT_MS if r["mode"] == "residual" else 0.0)
    row(f"U-Net {r['mode']}, seed {r['seed']}", r["n_train"], cost[tag], r["test"])
tf = base["timing_full_solves_ms_per_map"]
out(f"\nFull solves of the 40,960-unknown system (reference accuracy): hypre PCG+AMG {tf['hypre_pcg_amg']:.0f} ms ({tf['hypre_iterations'][0]} iterations), "
    f"FFT-PCG to 1e-8 {tf['fft_pcg_to_1e_8']:.0f} ms (median {tf['fft_pcg_iterations'][1]} iterations), sparse direct {tf['sparse_direct'] / 1e3:.0f} s.")
out("U-Net: 210k-parameter network of the original code; residual cost includes the perfect-bond FFT solve it takes as input.")

out("\n## Peak error by size of the void penalty (test set)\n")
bins = list(next(iter(runs.values()))["test"]["by_void_penalty"])
out("| method | " + " | ".join(f"penalty {b} (n={next(iter(runs.values()))['test']['by_void_penalty'][b]['n']})" for b in bins) + " |")
out("|---|" + "---|" * len(bins))
for nm, r in [("2-D silicon-sheet model", base["si_sheet_cg"]), ("FFT-PCG, 10 iterations", base["fft_pcg_10"])] + [(f"U-Net {t}", r["test"]) for t, r in runs.items()]:
    out(f"| {nm} | " + " | ".join(f"{r['by_void_penalty'][b]['peak_mae_K']:.3f}" for b in bins) + " |")

out("\n## Relative error by spatial-frequency band (test set; wavenumbers per tile)\n")
out("| method | low (1-3) | mid (4-10) | high (11+) |"); out("|---|---|---|---|")
for nm, r in [("2-D silicon-sheet model", base["si_sheet_cg"]), ("FFT-PCG, 10 iterations", base["fft_pcg_10"])] + [(f"U-Net {t}", r["test"]) for t, r in runs.items()]:
    out(f"| {nm} | " + " | ".join(f"{v:.4f}" for v in r["band_rel_err"].values()) + " |")
sp_ = base["spectral"]
out("\n| share of temperature-fluctuation variance | low (1-3) | mid (4-10) | high (11+) |"); out("|---|---|---|---|")
for k, nm in (("perfect_bond", "perfect bond"), ("with_voids", "with voids")):
    out(f"| {nm} | " + " | ".join(f"{v:.3f}" for v in sp_[k]["band_variance_share"].values()) + " |")
out("\n| ideal low-pass filter of the true field: mean peak change | " + " | ".join(sp_["with_voids"]["ideal_lowpass_peak"]) + " |")
out("|---|" + "---|" * 5)
for k, nm in (("perfect_bond", "perfect bond"), ("with_voids", "with voids")):
    out(f"| {nm} | " + " | ".join(f"{v['peak_bias_rel']:+.1%}" for v in sp_[k]["ideal_lowpass_peak"].values()) + " |")

out("\n## Grid refinement of the reference itself (same physical samples, hypre at every grid)\n")
for key, c in conv.items():
    out(f"\n{c['n_samples']} test samples, finest grid {key} x {key}:\n")
    out("| lateral grid | pixel [um] | unknowns | AMG iterations | s/solve | mean peak error vs finest [K] | mean abs | max abs | vs cell-averaged finest, mean abs [K] | mean void penalty [K] | field RMS error [K] |")
    out("|---|---|---|---|---|---|---|---|---|---|---|")
    for g, o in c["grids"].items():
        if g == "64_zfine":
            continue
        out(f"| {g} | {vl.L / int(g) * 1e6:.1f} | {o['unknowns']:,} | {o['amg_its'][0]}-{o['amg_its'][1]} | {o['secs_per_solve']:.2f} | {o['peak_err_mean_K']:+.3f} | "
            f"{o['peak_err_mean_abs_K']:.3f} | {o['peak_err_max_abs_K']:.3f} | {o['peak_err_vs_cell_averaged_fine_mean_abs_K']:.3f} | {o['mean_penalty_K']:.2f} | {o['field_rms_K']:.3f} |")
    z = c["z_refinement_at_64"]
    out(f"\nDoubling the through-thickness cells at 64 x 64 changes the peak by {z['peak_change_mean_K']:+.4f} K on average (max {z['peak_change_max_abs_K']:.4f} K).")
lim = json.load(open("../results/sheet_model_limits.json"))
out("\n## Where the 2-D silicon-sheet shortcut stands for less ideal stacks (first 40 test samples, full 3-D hypre solve as truth)\n")
out("| stack variant | mean peak rise [K] | mean void penalty [K] | shortcut peak MAE [K] | shortcut peak max error [K] |"); out("|---|---|---|---|---|")
for k, r in lim.items():
    out(f"| {k} | {r['mean_peak_K']:.1f} | {r['mean_penalty_K']:.1f} | {r['sheet_peak_mae_K']:.3f} | {r['sheet_peak_max_K']:.3f} |")
open("../results/summary_tables.md", "w").write("\n".join(lines) + "\n")
json.dump(dict(dataset=ds, unet_cost_ms=cost), open("../results/summary.json", "w"), indent=1)

# ------------------------------------------------------------------ figures
Tt, T0t, Pt, Vt = T[TEST], T0[TEST], P[TEST], V[TEST]
pred = {t: np.load(f"../results/pred_test_{t}.npy").astype(float) for t in runs}
bl = np.load("../results/pred_test_baselines.npz")
main_res = "residual_1800_seed0" if "residual_1800_seed0" in runs else next(t for t in runs if t.startswith("residual"))
main_pl = "plain_1800_seed0" if "plain_1800_seed0" in runs else next(t for t in runs if t.startswith("plain"))

# figure 1: examples
pen_t = Tt.max((1, 2)) - T0t.max((1, 2))
order = np.argsort(pen_t)
pick = [order[int(q * (len(order) - 1))] for q in (0.35, 0.65, 0.93)]
fig, ax = plt.subplots(len(pick), 6, figsize=(11, 1.75 * len(pick)))
ext = [0, vl.L * 1e3, 0, vl.L * 1e3]
for r, j in enumerate(pick):
    e_max = max(np.abs(pred[main_res][j] - Tt[j]).max(), np.abs(pred[main_pl][j] - Tt[j]).max())
    panels = [(Pt[j] / 1e6, "power [W/mm$^2$]", "inferno", None), (Vt[j], "void fraction", "gray_r", (0, 1)),
              (T0t[j], "rise, perfect bond [K]", "magma", None), (Tt[j], "rise, with voids [K]", "magma", None),
              (pred[main_pl][j] - Tt[j], "plain U-Net error [K]", "RdBu_r", (-e_max, e_max)),
              (pred[main_res][j] - Tt[j], "residual U-Net error [K]", "RdBu_r", (-e_max, e_max))]
    for c, (F, title, cmap, lim) in enumerate(panels):
        im = ax[r, c].imshow(F.T, origin="lower", extent=ext, cmap=cmap, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
        plt.colorbar(im, ax=ax[r, c], fraction=0.046, pad=0.03)
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0:
            ax[r, c].set_title(title)
    ax[r, 0].set_ylabel(f"penalty {pen_t[j]:.1f} K")
fig.savefig("../figures/fig_void_examples.pdf"); fig.savefig("../figures/fig_void_examples.png"); plt.close(fig)

# figure 2: results
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
a = ax[0]
ks = [1, 2, 3, 5, 10, 20, 30]
a.loglog([base[f"fft_pcg_{k}"]["ms_per_map"] for k in ks], [base[f"fft_pcg_{k}"]["peak_mae_K"] for k in ks], "o-", color="C0", ms=3, label="FFT-PCG, 1-30 iterations")
a.loglog(base["perfect_bond"]["ms_per_map"], base["perfect_bond"]["peak_mae_K"], "s", color="0.4", label="ignore voids")
a.loglog(base["si_sheet_cg"]["ms_per_map"], base["si_sheet_cg"]["peak_mae_K"], "*", color="C2", ms=9, label="2-D silicon-sheet model")
mk = dict(plain="^", residual="D")
seen = set()
for t, r in runs.items():
    lab = f"U-Net {r['mode']}, {r['n_train']} maps"
    a.loglog(cost[t], r["test"]["peak_mae_K"], mk[r["mode"]], color="C3" if r["n_train"] == 1800 else "C1", ms=5,
             mfc="none" if r["mode"] == "plain" else None, label=None if lab in seen else lab); seen.add(lab)
c64 = conv[256]["grids"]["64"]["peak_err_mean_abs_K"]
a.axhline(c64, color="k", ls=":", lw=0.8); a.text(2.0, c64 * 0.62, "error of the 64-grid\nreference vs 256 grid", fontsize=6)
a.axvline(tf["hypre_pcg_amg"], color="C4", ls="--", lw=0.8); a.text(tf["hypre_pcg_amg"] * 0.93, 3.0, "hypre full solve", rotation=90, fontsize=6, ha="right", color="C4")
a.set_xlabel("cost per map on one CPU thread [ms]"); a.set_ylabel("peak-temperature MAE [K]"); a.set_title("(a) accuracy vs cost, test set"); a.set_ylim(0.015, 40)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

a = ax[1]
for key, c, col in ((256, conv[256], "C0"), (512, conv[512], "C1")):
    g = [int(k) for k in c["grids"] if k != "64_zfine" and int(k) < key]
    a.loglog([vl.L / x * 1e6 for x in g], [c["grids"][str(x)]["peak_err_mean_abs_K"] for x in g], "o-", color=col, ms=3,
             label=f"vs {key} grid ({c['n_samples']} samples)")
a.axvline(vl.HEALING_LENGTH * 1e6, color="0.5", ls=":", lw=0.8); a.text(vl.HEALING_LENGTH * 1e6 * 1.05, 0.12, "healing length", rotation=90, fontsize=6)
a.axvline(50, color="C3", ls="--", lw=0.8); a.text(50 * 1.05, 0.12, "dataset grid", rotation=90, fontsize=6, color="C3")
a.set_xlabel("pixel size [um]"); a.set_ylabel("peak error of the solver itself [K]"); a.set_title("(b) grid refinement of the reference"); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))

a = ax[2]
for t, r in runs.items():
    h = r["history"]
    a.semilogy([x["step"] for x in h], [x["val_peak_mae_K"] for x in h], "-" if r["mode"] == "residual" else "--",
               color="C3" if r["n_train"] == 1800 else "C1", lw=0.9, alpha=1.0 if r["seed"] == 0 else 0.5, label=f"{r['mode']} {r['n_train']}, seed {r['seed']}")
a.set_xlabel("optimizer step"); a.set_ylabel("validation peak MAE [K]"); a.set_title("(c) training"); a.legend(loc="upper right", fontsize=5.5)

a = ax[3]
bands = list(band_masks())
w = 0.8 / (2 + len(runs)); x = np.arange(3)
items = [("2-D sheet model", base["si_sheet_cg"]["band_rel_err"], "C2"), ("FFT-PCG 10", base["fft_pcg_10"]["band_rel_err"], "C0")] + \
        [(f"U-Net {r['mode']} {r['n_train']}, seed {r['seed']}", r["test"]["band_rel_err"], f"C{3 + i}") for i, (t, r) in enumerate(runs.items())]
for i, (nm, be, col) in enumerate(items):
    a.bar(x + i * w, [be[b] for b in bands], w, label=nm, color=col)
a.set_yscale("log"); a.set_xticks(x + 0.4 - w / 2); a.set_xticklabels(bands); a.set_xlabel("wavenumber band [per tile]")
a.set_ylabel("relative error in band"); a.set_title("(d) error by spatial frequency"); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.subplots_adjust(wspace=0.36); fig.savefig("../figures/fig_void_results.pdf"); fig.savefig("../figures/fig_void_results.png"); plt.close(fig)

# figure 3: dataset
fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.7))
ax[0].hist(pen, bins=60, color="C0"); ax[0].set_yscale("log"); ax[0].set_xlabel("void penalty on the peak [K]"); ax[0].set_ylabel("samples"); ax[0].set_title("(a) void penalty, 2,400 samples")
ax[1].scatter(d["si_peak"], T.max((1, 2)), s=2, color="C3", label="diamond stack with voids")
ax[1].scatter(d["si_peak"], T0.max((1, 2)), s=2, color="C2", label="diamond stack, perfect bond")
ax[1].plot([40, 60], [40, 60], "k:", lw=0.8); ax[1].set_xlabel("peak rise, conventional Si stack [K]"); ax[1].set_ylabel("peak rise [K]"); ax[1].set_title("(b) peak rise above coolant"); ax[1].legend()
c = conv[512]["grids"]; g = [int(k) for k in c if k != "64_zfine"]
ax[2].semilogx([vl.L / x * 1e6 for x in g], [c[str(x)]["mean_penalty_K"] for x in g], "o-", ms=3)
ax[2].axvline(vl.HEALING_LENGTH * 1e6, color="0.5", ls=":", lw=0.8); ax[2].set_xlabel("pixel size [um]"); ax[2].set_ylabel("mean void penalty [K]")
ax[2].set_title(f"(c) penalty seen at each grid ({conv[512]['n_samples']} samples)")
fig.tight_layout(); fig.savefig("../figures/fig_void_dataset.pdf"); fig.savefig("../figures/fig_void_dataset.png"); plt.close(fig)
print("figures written")
