"""How well does the 64 x 64 grid (50 um pixels) resolve the voids?

The same physical samples (power map, void discs, power level) are rasterized and solved at several
lateral resolutions and one finer through-thickness grid. Reported against the finest lateral grid:
peak temperature, void penalty (peak with voids - peak without), and the field error after averaging
the fine solution onto the coarse cells ('peak vs avg' = peak error against the cell-averaged fine
solution, which removes the effect of simply sampling a peaked field more finely).

    python convergence_check.py [n_samples] [finest_n]
"""
import sys, json, time
import numpy as np
import voidlib as vl

SEED = 2026
ns = int(sys.argv[1]) if len(sys.argv) > 1 else 20
finest = int(sys.argv[2]) if len(sys.argv) > 2 else 256
grids = [g for g in (16, 32, 64, 128, 256, 512) if g <= finest]
ids = list(range(2100, 2100 + ns))                                    # first test samples

down = lambda F, n: F.reshape(n, F.shape[0] // n, n, F.shape[0] // n).mean(axis=(1, 3))
rec = {g: dict(peak=[], peak_perfect=[], its=[], secs=[], field_rms=[], field_max=[], peak_vs_avg=[]) for g in grids}
rec["64_zfine"] = dict(peak=[], peak_perfect=[])
t0 = time.time()
for i in ids:
    p = vl.sample_params(SEED, i); scale = vl.power_scale(p)
    sol = {g: vl.solve_sample(p, g, scale) for g in grids}
    zf = vl.solve_sample(p, 64, scale, nz_si=4, nz_dia=16, grade=1.25)
    rec["64_zfine"]["peak"].append(zf["T"].max()); rec["64_zfine"]["peak_perfect"].append(zf["T_perfect"].max())
    for g in grids:
        s = sol[g]; r = rec[g]
        r["peak"].append(s["T"].max()); r["peak_perfect"].append(s["T_perfect"].max()); r["its"].append(s["its"]); r["secs"].append(s["secs"])
        e = s["T"] - down(sol[finest]["T"], g)
        r["peak_vs_avg"].append(s["T"].max() - down(sol[finest]["T"], g).max())   # same cell size on both sides
        r["field_rms"].append(np.sqrt((e ** 2).mean())); r["field_max"].append(np.abs(e).max())
    print(f"sample {i}: {time.time() - t0:.0f} s", flush=True)

A = lambda x: np.asarray(x, float)
ref_peak, ref_pen = A(rec[finest]["peak"]), A(rec[finest]["peak"]) - A(rec[finest]["peak_perfect"])
out = dict(n_samples=ns, finest=finest, sample_ids=[ids[0], ids[-1]], pixel_um={g: vl.L / g * 1e6 for g in grids}, grids={})
print(f"{'grid':>9s} {'pixel um':>8s} {'unknowns':>9s} {'AMG its':>8s} {'s/solve':>8s} {'peak err K: mean':>17s} {'mean abs':>9s} {'max abs':>8s} "
      f"{'penalty K':>10s} {'field rms K':>11s} {'field max K':>11s} {'peak vs avg':>11s}")
for g in grids + ["64_zfine"]:
    r = rec[g]; pk = A(r["peak"]); pen = pk - A(r["peak_perfect"]); e = pk - ref_peak
    o = dict(peak_err_mean_K=float(e.mean()), peak_err_mean_abs_K=float(np.abs(e).mean()), peak_err_max_abs_K=float(np.abs(e).max()),
             peak_err_rel_mean_abs=float(np.abs(e / ref_peak).mean()), mean_penalty_K=float(pen.mean()),
             penalty_err_mean_abs_K=float(np.abs(pen - ref_pen).mean()), mean_peak_K=float(pk.mean()))
    if g != "64_zfine":
        o.update(unknowns=int(g * g * (vl.NZ_SI + vl.NZ_DIA)), amg_its=[int(min(r["its"])), int(max(r["its"]))], secs_per_solve=float(np.mean(r["secs"])),
                 field_rms_K=float(np.mean(r["field_rms"])), peak_err_vs_cell_averaged_fine_mean_abs_K=float(np.abs(A(r["peak_vs_avg"])).mean()), field_maxabs_mean_K=float(np.mean(r["field_max"])))
        print(f"{g:9d} {vl.L / g * 1e6:8.1f} {o['unknowns']:9d} {str(o['amg_its']):>8s} {o['secs_per_solve']:8.2f} {o['peak_err_mean_K']:17.3f} "
              f"{o['peak_err_mean_abs_K']:9.3f} {o['peak_err_max_abs_K']:8.3f} {o['mean_penalty_K']:10.3f} {o['field_rms_K']:11.3f} {o['field_maxabs_mean_K']:11.3f} {o['peak_err_vs_cell_averaged_fine_mean_abs_K']:11.3f}")
    else:
        print(f"{g:>9s} (4 Si + 16 diamond cells in z, 64 x 64 laterally): peak err vs finest lateral grid mean {o['peak_err_mean_K']:.3f}, "
              f"mean abs {o['peak_err_mean_abs_K']:.3f}, max abs {o['peak_err_max_abs_K']:.3f} K; mean penalty {o['mean_penalty_K']:.3f} K")
    out["grids"][str(g)] = o
# through-thickness effect at fixed lateral grid
e = A(rec["64_zfine"]["peak"]) - A(rec[64]["peak"])
out["z_refinement_at_64"] = dict(peak_change_mean_K=float(e.mean()), peak_change_max_abs_K=float(np.abs(e).max()))
print("z refinement at 64 x 64: peak change mean %.4f K, max abs %.4f K" % (e.mean(), np.abs(e).max()))
json.dump(out, open(f"../results/convergence_{finest}.json", "w"), indent=1)
