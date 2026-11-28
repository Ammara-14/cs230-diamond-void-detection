"""Follow-up check 3: solver scaling for the 2-D silicon-sheet system up to about one million unknowns.

Same three test samples at 256, 512 and 1024 cells per side (the last is roughly the unknown count of a
full die at 25 um pixels). Jacobi-preconditioned CG against hypre PCG+AMG, both to a relative residual of 1e-8.
Only solver behaviour is measured here; below about 10 um pixels the sheet model itself is not meaningful.
"""
import json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import voidlib as vl

SEED = 2026
dz, kap, ib = vl.z_grid()
out = {}
print(f"{'grid':>5s} {'unknowns':>9s} {'Jacobi-CG its':>13s} {'s':>7s} {'hypre its':>9s} {'s':>7s} {'max diff K':>10s}")
for g in (256, 512, 1024):
    idx = np.arange(g * g).reshape(g, g)
    rows = np.concatenate([idx.ravel()] * 4)
    cols = np.concatenate([np.roll(idx, s, a).ravel() for s in (1, -1) for a in (0, 1)])
    Lap = sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(g * g, g * g)) + 4 * sp.eye(g * g)
    M0 = vl.fft_inverse(g, dz, kap, ib, 1.0 / vl.R_BOND); area = (vl.L / g) ** 2
    r = dict(cg_its=[], cg_s=[], hy_its=[], hy_s=[], diff=[])
    for i in (2100, 2101, 2102):
        p = vl.sample_params(SEED, i)
        P, V = vl.rasterize(p, g, ss=2); P = P * vl.power_scale(p)
        b = np.zeros(len(dz) * g * g); b[: g * g] = (P * area).ravel()
        x0 = M0(b); Td = x0.reshape(len(dz), g, g)[ib + 1]
        Ge = 1.0 / (vl.T_SI / (2 * vl.K_SI) + 1.0 / vl.bond_conductance(V) + dz[ib + 1] / (2 * kap[ib + 1]))
        S = ((vl.K_SI * vl.T_SI / area) * Lap + sp.diags(Ge.ravel())).tocsr(); rhs = (P + Ge * Td).ravel()
        cnt = [0]; Dinv = 1.0 / S.diagonal(); t = time.perf_counter()
        xc, _ = spla.cg(S, rhs, x0=x0[: g * g], M=spla.LinearOperator(S.shape, matvec=lambda v: v * Dinv), rtol=1e-8, maxiter=50000,
                        callback=lambda _: cnt.__setitem__(0, cnt[0] + 1))
        r["cg_s"].append(time.perf_counter() - t); r["cg_its"].append(cnt[0])
        xh, ih, th = vl.hypre_solve(S, rhs)
        r["hy_its"].append(ih); r["hy_s"].append(th); r["diff"].append(float(np.abs(xh - xc).max()))
    out[str(g)] = dict(unknowns=g * g, jacobi_cg_its=r["cg_its"], jacobi_cg_secs=float(np.mean(r["cg_s"])), hypre_its=r["hy_its"],
                       hypre_secs=float(np.mean(r["hy_s"])), max_diff_K=max(r["diff"]))
    print(f"{g:5d} {g * g:9d} {str(r['cg_its']):>13s} {np.mean(r['cg_s']):7.2f} {str(r['hy_its']):>9s} {np.mean(r['hy_s']):7.2f} {max(r['diff']):10.1e}", flush=True)
json.dump(out, open("../results/followup/sheet_solver_scaling.json", "w"), indent=1)
