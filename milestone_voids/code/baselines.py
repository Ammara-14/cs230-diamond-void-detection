"""Cheap non-learned baselines on the test set (samples 2100-2399), with cost per map.

  perfect_bond      : ignore the voids (FFT solve with the good bond everywhere)
  effective_medium  : uniform bond with the tile-averaged conductance (FFT solve)
  pointwise_series  : perfect-bond solution + local flux x extra bond resistance (no lateral heat flow)
  si_sheet          : 2-D model of the silicon film over a frozen diamond temperature (4,096 unknowns),
                      sparse direct solve; si_sheet_cg = same model with Jacobi-preconditioned CG
  fft_pcg_k         : k iterations of FFT-preconditioned conjugate gradients on the full 3-D system
  hypre / direct    : full solves, for timing only (hypre is the reference itself)

Also: how much of the temperature field sits at high spatial frequency with and without voids, and
what an ideal low-pass filter of the true field does to the peak.
"""
import json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import voidlib as vl
from metrics import load, metrics, TEST, band_masks

d = load()
P, V, T, T0 = d["P"][TEST], d["V"][TEST], d["T"][TEST], d["T_perfect"][TEST]
m, n = len(P), vl.N
dz, kap, ib = vl.z_grid()
dx = vl.L / n; area = dx * dx
M_perfect = vl.fft_inverse(n, dz, kap, ib, 1.0 / vl.R_BOND)
ITERS = [1, 2, 3, 5, 10, 20, 30]

# 2-D lateral Laplacian (periodic) for the silicon-sheet model
idx = np.arange(n * n).reshape(n, n)
rows = np.concatenate([idx.ravel()] * 4)
cols = np.concatenate([np.roll(idx, s, a).ravel() for s in (1, -1) for a in (0, 1)])
Lap = sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(n * n, n * n)) + 4 * sp.eye(n * n)

pred = {k: np.zeros_like(T) for k in ["perfect_bond", "effective_medium", "pointwise_series", "si_sheet", "si_sheet_cg"] +
        [f"fft_pcg_{k}" for k in ITERS]}
secs = {k: 0.0 for k in list(pred) + ["hypre_full", "direct_full", "fft_pcg_to_1e-8"]}
its_full, its_fftpcg = [], []
for j in range(m):
    G = vl.bond_conductance(V[j])
    A, b = vl.assemble(P[j], G, dz, kap, ib)

    t = time.perf_counter(); x0 = M_perfect(b); secs["perfect_bond"] += time.perf_counter() - t
    pred["perfect_bond"][j] = vl.surface(x0, P[j], dz, kap)

    t = time.perf_counter()
    M_eff = vl.fft_inverse(n, dz, kap, ib, G.mean()); xe = M_eff(b)
    secs["effective_medium"] += time.perf_counter() - t
    pred["effective_medium"][j] = vl.surface(xe, P[j], dz, kap)

    t = time.perf_counter()
    pred["pointwise_series"][j] = pred["perfect_bond"][j] + P[j] * (1.0 / G - vl.R_BOND)
    secs["pointwise_series"] += time.perf_counter() - t

    # silicon sheet: -k t lap(Ts) + Ge (Ts - Td) = P, Td = diamond-top temperature of the perfect-bond solution
    t = time.perf_counter()
    x0 = M_perfect(b)
    Td = x0.reshape(len(dz), n, n)[ib + 1]                               # first diamond cell
    Ge = 1.0 / (vl.T_SI / (2 * vl.K_SI) + 1.0 / G + dz[ib + 1] / (2 * kap[ib + 1]))
    S = (vl.K_SI * vl.T_SI / area) * Lap + sp.diags(Ge.ravel())
    Ts = spla.spsolve(S.tocsc(), (P[j] + Ge * Td).ravel()).reshape(n, n)
    pred["si_sheet"][j] = Ts + P[j] * vl.T_SI / (2 * vl.K_SI)
    secs["si_sheet"] += time.perf_counter() - t

    # same model, solved with Jacobi-preconditioned CG instead of a sparse direct solve
    t = time.perf_counter()
    x0 = M_perfect(b)
    Td = x0.reshape(len(dz), n, n)[ib + 1]
    S = (vl.K_SI * vl.T_SI / area) * Lap + sp.diags(Ge.ravel())
    Dinv = 1.0 / S.diagonal()
    Ts, _ = spla.cg(S, (P[j] + Ge * Td).ravel(), x0=x0[: n * n], M=spla.LinearOperator(S.shape, matvec=lambda r: r * Dinv),
                    rtol=1e-8, maxiter=2000)
    pred["si_sheet_cg"][j] = Ts.reshape(n, n) + P[j] * vl.T_SI / (2 * vl.K_SI)
    secs["si_sheet_cg"] += time.perf_counter() - t

    # truncated FFT-preconditioned CG, started from the perfect-bond solution
    for k in ITERS:
        t = time.perf_counter()
        xk = vl.fft_pcg(A, b, M_eff, M_perfect(b), [k])[k]
        secs[f"fft_pcg_{k}"] += time.perf_counter() - t
        pred[f"fft_pcg_{k}"][j] = vl.surface(xk, P[j], dz, kap)

    if j < 60:                                                           # full solves, timing only
        x, it, s = vl.hypre_solve(A, b); secs["hypre_full"] += s; its_full.append(it)
        if j < 3:                                                        # about 20 s each
            t = time.perf_counter(); xd = spla.spsolve(A.tocsc(), b); secs["direct_full"] += time.perf_counter() - t
        assert np.abs(vl.surface(x, P[j], dz, kap) - T[j]).max() < 1e-3
        cnt = [0]
        t = time.perf_counter()
        spla.cg(A, b, x0=M_perfect(b), M=spla.LinearOperator(A.shape, matvec=M_eff), rtol=1e-8, maxiter=2000,
                callback=lambda _: cnt.__setitem__(0, cnt[0] + 1))
        secs["fft_pcg_to_1e-8"] += time.perf_counter() - t; its_fftpcg.append(cnt[0])

secs["pointwise_series"] += secs["perfect_bond"]
res = {}
for k in pred:
    res[k] = metrics(pred[k], T, T0); res[k]["ms_per_map"] = secs[k] / m * 1e3
res["timing_full_solves_ms_per_map"] = dict(
    hypre_pcg_amg=secs["hypre_full"] / 60 * 1e3, hypre_iterations=[int(min(its_full)), int(max(its_full))],
    sparse_direct=secs["direct_full"] / 3 * 1e3, fft_pcg_to_1e_8=secs["fft_pcg_to_1e-8"] / 60 * 1e3,
    fft_pcg_iterations=[int(min(its_fftpcg)), int(np.median(its_fftpcg)), int(max(its_fftpcg))],
    unknowns=int(len(dz) * n * n))

# spectral content with and without voids, and an ideal low-pass filter of the true field
k1 = np.fft.fftfreq(n) * n
kr = np.sqrt(k1[:, None] ** 2 + k1[None, :] ** 2)
spec = {}
for name, F in (("with_voids", T), ("perfect_bond", T0)):
    S = np.abs(np.fft.fft2(F - F.mean((1, 2), keepdims=True))) ** 2
    spec[name] = dict(band_variance_share={b: float(S[:, mk].sum() / S.sum()) for b, mk in band_masks(n).items()})
    lp = {}
    for kc in (3, 6, 10, 16, 24):
        Flp = np.real(np.fft.ifft2(np.fft.fft2(F) * (kr <= kc)))
        e = Flp.max((1, 2)) - F.max((1, 2))
        lp[f"kc={kc}"] = dict(peak_bias_K=float(e.mean()), peak_bias_rel=float((e / F.max((1, 2))).mean()))
    spec[name]["ideal_lowpass_peak"] = lp
res["spectral"] = spec
json.dump(res, open("../results/baselines.json", "w"), indent=1)
np.savez_compressed("../results/pred_test_baselines.npz", **{k: pred[k].astype(np.float32) for k in ("si_sheet_cg", "fft_pcg_3", "fft_pcg_10")})

print(f"{'baseline':22s} {'ms/map':>8s} {'peakMAE':>8s} {'bias':>8s} {'p90':>8s} {'relL2':>7s}")
for k in pred:
    r = res[k]
    print(f"{k:22s} {r['ms_per_map']:8.2f} {r['peak_mae_K']:8.3f} {r['peak_bias_K']:8.3f} {r['peak_p90_K']:8.3f} {r['relL2_fluct_median']:7.3f}")
print(json.dumps(res["timing_full_solves_ms_per_map"]))
print(json.dumps(spec, indent=1))
