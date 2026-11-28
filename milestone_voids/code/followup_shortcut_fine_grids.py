"""Follow-up check 1: does the 2-D silicon-sheet shortcut still match the 3-D solve on finer grids?

For the same physical test samples, at each lateral grid:
  - full 3-D finite-volume solve with hypre (truth at that grid)
  - 2-D sheet model on the same grid (sparse direct solve, so solver error plays no role)
Also timed on the 2-D system: Jacobi-preconditioned CG and hypre PCG+AMG, both to 1e-8.

    python followup_shortcut_fine_grids.py [n_samples] [finest_n]
"""
import sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import voidlib as vl

SEED = 2026
ns = int(sys.argv[1]) if len(sys.argv) > 1 else 20
finest = int(sys.argv[2]) if len(sys.argv) > 2 else 256
grids = [g for g in (64, 128, 256, 512) if g <= finest]
ids = list(range(2100, 2100 + ns))
dz, kap, ib = vl.z_grid()


def lap2d(n):
    idx = np.arange(n * n).reshape(n, n)
    rows = np.concatenate([idx.ravel()] * 4)
    cols = np.concatenate([np.roll(idx, s, a).ravel() for s in (1, -1) for a in (0, 1)])
    return sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(n * n, n * n)) + 4 * sp.eye(n * n)


LAP = {g: lap2d(g) for g in grids}
M0 = {g: vl.fft_inverse(g, dz, kap, ib, 1.0 / vl.R_BOND) for g in grids}
rec = {g: dict(e_peak=[], e_field_max=[], e_field_rms=[], peak3d=[], peak2d=[], pen=[], t3d=[], its3d=[],
               t2d_direct=[], t2d_cg=[], its2d_cg=[], t2d_hypre=[], its2d_hypre=[]) for g in grids}
t0 = time.time()
for i in ids:
    p = vl.sample_params(SEED, i); scale = vl.power_scale(p)
    for g in grids:
        P, V = vl.rasterize(p, g); P = P * scale
        G = vl.bond_conductance(V); area = (vl.L / g) ** 2
        A, b = vl.assemble(P, G, dz, kap, ib)
        x, its, secs = vl.hypre_solve(A, b)
        T3 = vl.surface(x, P, dz, kap)
        x0 = M0[g](b); T0 = vl.surface(x0, P, dz, kap)
        Td = x0.reshape(len(dz), g, g)[ib + 1]
        Ge = 1.0 / (vl.T_SI / (2 * vl.K_SI) + 1.0 / G + dz[ib + 1] / (2 * kap[ib + 1]))
        S = ((vl.K_SI * vl.T_SI / area) * LAP[g] + sp.diags(Ge.ravel())).tocsr()
        rhs = (P + Ge * Td).ravel()
        t = time.perf_counter(); Ts = spla.spsolve(S.tocsc(), rhs); td = time.perf_counter() - t
        T2 = Ts.reshape(g, g) + P * vl.T_SI / (2 * vl.K_SI)
        cnt = [0]; Dinv = 1.0 / S.diagonal()
        t = time.perf_counter()
        spla.cg(S, rhs, x0=x0[: g * g], M=spla.LinearOperator(S.shape, matvec=lambda r: r * Dinv), rtol=1e-8, maxiter=20000,
                callback=lambda _: cnt.__setitem__(0, cnt[0] + 1))
        tcg = time.perf_counter() - t
        _, ih, th = vl.hypre_solve(S, rhs)
        r = rec[g]
        r["e_peak"].append(T2.max() - T3.max()); r["e_field_max"].append(np.abs(T2 - T3).max()); r["e_field_rms"].append(np.sqrt(((T2 - T3) ** 2).mean()))
        r["peak3d"].append(T3.max()); r["peak2d"].append(T2.max()); r["pen"].append(T3.max() - T0.max())
        r["t3d"].append(secs); r["its3d"].append(its); r["t2d_direct"].append(td); r["t2d_cg"].append(tcg); r["its2d_cg"].append(cnt[0])
        r["t2d_hypre"].append(th); r["its2d_hypre"].append(ih)
    print(f"sample {i}: {time.time() - t0:.0f} s", flush=True)

A_ = lambda v: np.asarray(v, float)
out = dict(n_samples=ns, finest=finest, si_thickness_um=vl.T_SI * 1e6, grids={})
print(f"{'grid':>5s} {'pixel um':>8s} {'pixel/tSi':>9s} | {'2D-3D peak: MAE':>15s} {'bias':>7s} {'max':>6s} {'field max':>9s} | {'3D vs finest 3D':>15s} {'2D vs finest 3D':>15s} | "
      f"{'3D hypre s (its)':>17s} {'2D direct s':>11s} {'2D Jacobi-CG s (its)':>21s} {'2D hypre s (its)':>17s}")
ref = A_(rec[finest]["peak3d"])
for g in grids:
    r = rec[g]; e = A_(r["e_peak"])
    o = dict(pixel_um=vl.L / g * 1e6, unknowns_3d=int(g * g * len(dz)), unknowns_2d=int(g * g),
             shortcut_peak_mae_K=float(np.abs(e).mean()), shortcut_peak_bias_K=float(e.mean()), shortcut_peak_max_K=float(np.abs(e).max()),
             shortcut_field_maxabs_mean_K=float(A_(r["e_field_max"]).mean()), shortcut_field_rms_mean_K=float(A_(r["e_field_rms"]).mean()),
             mean_penalty_K=float(A_(r["pen"]).mean()),
             peak_err_3d_vs_finest_3d_mae_K=float(np.abs(A_(r["peak3d"]) - ref).mean()),
             peak_err_2d_vs_finest_3d_mae_K=float(np.abs(A_(r["peak2d"]) - ref).mean()),
             secs_3d_hypre=float(np.mean(r["t3d"])), its_3d_hypre=[int(min(r["its3d"])), int(max(r["its3d"]))],
             secs_2d_direct=float(np.mean(r["t2d_direct"])), secs_2d_jacobi_cg=float(np.mean(r["t2d_cg"])),
             its_2d_jacobi_cg=[int(min(r["its2d_cg"])), int(np.median(r["its2d_cg"])), int(max(r["its2d_cg"]))],
             secs_2d_hypre=float(np.mean(r["t2d_hypre"])), its_2d_hypre=[int(min(r["its2d_hypre"])), int(max(r["its2d_hypre"]))])
    out["grids"][str(g)] = o
    print(f"{g:5d} {o['pixel_um']:8.2f} {o['pixel_um'] / (vl.T_SI * 1e6):9.2f} | {o['shortcut_peak_mae_K']:15.3f} {o['shortcut_peak_bias_K']:+7.3f} {o['shortcut_peak_max_K']:6.3f} "
          f"{o['shortcut_field_maxabs_mean_K']:9.3f} | {o['peak_err_3d_vs_finest_3d_mae_K']:15.3f} {o['peak_err_2d_vs_finest_3d_mae_K']:15.3f} | "
          f"{o['secs_3d_hypre']:8.2f} ({o['its_3d_hypre'][0]}-{o['its_3d_hypre'][1]}) {o['secs_2d_direct']:11.3f} "
          f"{o['secs_2d_jacobi_cg']:9.3f} ({o['its_2d_jacobi_cg'][1]} med, {o['its_2d_jacobi_cg'][2]} max) {o['secs_2d_hypre']:8.3f} ({o['its_2d_hypre'][0]}-{o['its_2d_hypre'][1]})")
json.dump(out, open(f"../results/followup/shortcut_fine_grids_{finest}.json", "w"), indent=1)
