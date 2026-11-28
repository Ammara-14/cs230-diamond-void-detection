"""Independent checks of the finite-volume solver and of the supplied nonlinear dataset.
Uses only the SciPy Jacobi-CG backend of fv.py (no hypre needed).

Run from assessment/rerun_original:  PYTHONPATH=. python ../scripts/03_solver_checks.py
"""
import json, time, sys
import numpy as np
from thermal import STACKS, transfer, N
import fv
from fv import solve, build_grid, assemble, linear_solve, k_silicon, T_COOLANT

L = 12.8e-3; dx = L / N
d = np.load("data_coarse.npz")
P_all = d["P"].astype(np.float64)
Tnl = np.concatenate([np.load("fv_si_0_1200.npz")["T"], np.load("fv_si_1200_2400.npz")["T"]]).astype(np.float64)
pic = np.concatenate([np.load("fv_si_0_1200.npz")["picard"], np.load("fv_si_1200_2400.npz")["picard"]])
out = {}

# ---- 1. does the supplied dataset reproduce from this code + regenerated power maps? ----------------
idx = [0, 7, 451, 1199, 1200, 1873, 2000, 2001, 2137, 2399]
hot = int(np.argmax(Tnl.max((1, 2)))); idx.append(hot)
rows = []
for i in idx:
    t0 = time.perf_counter()
    T, s = solve(P_all[i], STACKS["Si"], dx, [8, 8], grade=1.5, k_of_T=True, backend="cg")
    rows.append(dict(i=i, max_abs_diff_K=float(np.abs(T - Tnl[i]).max()), peak_diff_K=float(T.max() - Tnl[i].max()),
                     peak_rise_K=float(T.max()), picard=s["solves"], picard_supplied=int(pic[i]),
                     cg_its=s["iterations"], solve_s=s["time"], wall_s=time.perf_counter() - t0))
    print("resolve", rows[-1], flush=True)
out["resolve_supplied_dataset"] = dict(rows=rows, worst_max_abs_diff_K=max(r["max_abs_diff_K"] for r in rows))

# ---- 2. linear FV vs exact Fourier (the draft: 0.34 % Si, 0.17 % SCD of the peak) --------------------
P = P_all[2000]
k1 = 2 * np.pi * np.fft.fftfreq(N, dx)
KX, KY = np.meshgrid(k1, k1, indexing="ij")
K_cont = np.sqrt(KX**2 + KY**2)
K_disc = np.sqrt((2 - 2 * np.cos(KX * dx)) + (2 - 2 * np.cos(KY * dx))) / dx
lin = {}
for name, nzs in {"Si": [(8, 8), (16, 16)], "SCD": [(2, 8), (4, 16)]}.items():
    st = STACKS[name]
    exact = np.real(np.fft.ifft2(transfer(st, K_cont) * np.fft.fft2(P)))
    semi = np.real(np.fft.ifft2(transfer(st, K_disc) * np.fft.fft2(P)))
    for nz in nzs:
        T, s = solve(P, st, dx, list(nz), grade=1.5, backend="cg")
        lin[f"{name}_nz{nz}"] = dict(unknowns=s["unknowns"], cg_its=s["iterations"][0], time=s["time"],
                                     err_vs_zexact_K=float(np.abs(T - semi).max()),
                                     err_vs_continuous_K=float(np.abs(T - exact).max()),
                                     err_vs_continuous_frac_of_peak=float(np.abs(T - exact).max() / exact.max()),
                                     peak_err_K=float(T.max() - exact.max()))
        print("linear", name, nz, lin[f"{name}_nz{nz}"], flush=True)
out["linear_fv_vs_fourier_map2000"] = lin

# ---- 3. 1D check with k(T): uniform flux, exact answer from the Kirchhoff transform --------------------
si = STACKS["Si"]; d_si = si["layers"][0][2]
R_below = si["layers"][1][1] + si["layers"][2][2] / si["layers"][2][1] + 1.0 / si["h"]
one_d = {}
for q in (0.5e6, 1.5e6, 3.0e6):
    Tb = T_COOLANT + q * R_below
    m = 0.3; kref = k_silicon(Tb)
    theta = q * d_si / kref                                       # Kirchhoff variable at the top, relative to Tb
    exact = Tb * (1 - m * theta / Tb) ** (-1 / m) - T_COOLANT
    T, s = solve(np.full((4, 4), q), si, dx, [8, 8], grade=1.5, k_of_T=True, backend="cg", picard_tol=1e-7)
    one_d[f"q={q/1e6:.1f}W/mm2"] = dict(exact_rise_K=float(exact), fv_rise_K=float(T.mean()),
                                        rel_err=float(abs(T.mean() - exact) / exact), picard=s["solves"])
    print("1D", one_d[f"q={q/1e6:.1f}W/mm2"], flush=True)
out["one_d_kT"] = one_d

# ---- 4. is the FV "truth" converged in z? refine and compare with the Kirchhoff-FFT solution -------------
try:
    kfft = np.load("../results/pred_kirchhoff_iter_disc.npy").astype(np.float64)      # test maps 2000..2399
except FileNotFoundError:
    kfft = None
conv = []
test_ids = [2000, 2137, int(2000 + np.argmax(Tnl[2000:].max((1, 2))))]
for i in test_ids:
    row = dict(i=i, supplied_peak_K=float(Tnl[i].max()),
               kirchhoff_fft_peak_K=None if kfft is None else float(kfft[i - 2000].max()))
    for nz in ([8, 8], [16, 8], [32, 8], [32, 16]):
        T, s = solve(P_all[i], STACKS["Si"], dx, nz, grade=1.5, k_of_T=True, backend="cg")
        row[f"fv_peak_nz{nz}"] = float(T.max())
        if kfft is not None:
            row[f"fv_minus_kfft_maxabs_nz{nz}"] = float(np.abs(T - kfft[i - 2000]).max())
        row[f"time_nz{nz}"] = s["time"]
    conv.append(row); print("zconv", row, flush=True)
out["z_refinement_nonlinear"] = conv

# ---- 5. where does the time go at production settings (64x64x16)? ---------------------------------------
P = P_all[2001]
dzs, kap, is_si, R_b = build_grid(STACKS["Si"], [8, 8], 1.5)
kcell = np.broadcast_to(kap[:, None, None], (len(dzs), N, N)).copy()
t0 = time.perf_counter(); A, b = assemble(P, dx, dzs, kcell, R_b, STACKS["Si"]["h"]); t_asm = time.perf_counter() - t0
x, info = linear_solve(A, b, "cg")
T, s = solve(P, STACKS["Si"], dx, [8, 8], grade=1.5, k_of_T=True, backend="cg")
out["timing_64x64x16"] = dict(assemble_s=t_asm, cg_cold_solve_s=info["time"], cg_cold_its=info["iterations"],
                              picard_cg_its_with_warm_start=s["iterations"], picard_solve_total_s=s["time"])
print("timing", out["timing_64x64x16"], flush=True)

json.dump(out, open("../results/03_solver_checks.json", "w"), indent=1)
