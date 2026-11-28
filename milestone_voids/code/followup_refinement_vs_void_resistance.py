"""Follow-up check 2: is the grid needed for the peak set by the healing length?

The dataset used one void resistance (1000 x bond), hence one healing length (155 um), so a rule such
as "N cells per healing length" cannot be read off it. Here the same 20 test samples (same power maps
and void discs) are re-solved with other void resistances, i.e. other healing lengths
sqrt(k_Si t_Si R_void), on grids 16-256. Error is against the 256 grid of the same resistance.

    python followup_refinement_vs_void_resistance.py [n_samples]
"""
import sys, json, time
import numpy as np
import voidlib as vl

SEED = 2026
ns = int(sys.argv[1]) if len(sys.argv) > 1 else 20
grids = [16, 32, 64, 128, 256]
ids = list(range(2100, 2100 + ns))
params = [vl.sample_params(SEED, i) for i in ids]
scales = [vl.power_scale(p) for p in params]
out = {}
print(f"{'void x bond':>11s} {'healing um':>10s} {'penalty K':>9s} | peak error vs 256 grid, mean abs [K] (and as % of mean penalty) at pixel 200 / 100 / 50 / 25 um")
for factor in (30.0, 100.0, 300.0, 1000.0, 3000.0):
    vl.VOID_FACTOR = factor
    xi = np.sqrt(vl.K_SI * vl.T_SI * factor * vl.R_BOND)
    pk = {g: [] for g in grids}; pk0 = {g: [] for g in grids}
    t0 = time.time()
    for p, sc in zip(params, scales):
        for g in grids:
            s = vl.solve_sample(p, g, sc)
            pk[g].append(s["T"].max()); pk0[g].append(s["T_perfect"].max())
    ref = np.array(pk[256]); pen = ref - np.array(pk0[256])
    o = dict(void_factor=factor, healing_length_um=xi * 1e6, mean_penalty_K=float(pen.mean()), secs=time.time() - t0, grids={})
    for g in grids[:-1]:
        e = np.array(pk[g]) - ref
        o["grids"][str(g)] = dict(pixel_um=vl.L / g * 1e6, cells_per_healing_length=xi / (vl.L / g),
                                  peak_err_mean_abs_K=float(np.abs(e).mean()), peak_err_mean_K=float(e.mean()), peak_err_max_abs_K=float(np.abs(e).max()),
                                  rel_to_mean_penalty=float(np.abs(e).mean() / pen.mean()),
                                  penalty_err_mean_abs_K=float(np.abs((np.array(pk[g]) - np.array(pk0[g])) - pen).mean()))
    out[f"{factor:g}"] = o
    print(f"{factor:11g} {xi * 1e6:10.0f} {pen.mean():9.2f} | " +
          "   ".join(f"{o['grids'][str(g)]['peak_err_mean_abs_K']:.3f} ({o['grids'][str(g)]['rel_to_mean_penalty']:.1%}, {o['grids'][str(g)]['cells_per_healing_length']:.1f} cells)"
                     for g in grids[:-1]), flush=True)
json.dump(out, open("../results/followup/refinement_vs_void_resistance.json", "w"), indent=1)
