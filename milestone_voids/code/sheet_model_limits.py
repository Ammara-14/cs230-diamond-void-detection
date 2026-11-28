"""Where does the 2-D silicon-sheet shortcut stop working?

The shortcut freezes the diamond temperature at its perfect-bond value and solves only a 2-D problem
in the silicon film. This probe repeats the comparison (shortcut vs full 3-D hypre solve) on the first
40 test samples for less ideal stacks: lower-conductivity or thinner heat spreader, weaker cooling,
thicker silicon. Same power maps and void maps as the dataset; nothing here is used for training.
"""
import json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import voidlib as vl
from metrics import load, TEST

d = load()
P, V = d["P"][TEST][:40], d["V"][TEST][:40]
n = vl.N; area = (vl.L / n) ** 2
idx = np.arange(n * n).reshape(n, n)
rows = np.concatenate([idx.ravel()] * 4)
cols = np.concatenate([np.roll(idx, s, a).ravel() for s in (1, -1) for a in (0, 1)])
Lap = sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(n * n, n * n)) + 4 * sp.eye(n * n)

VARIANTS = {
    "dataset stack (2000 W/mK, 600 um diamond, h=1e5, 10 um Si)": {},
    "diamond 1000 W/mK (polycrystalline grade)": dict(K_DIA=1000.0),
    "spreader 400 W/mK (copper-like)": dict(K_DIA=400.0),
    "spreader 150 W/mK (silicon-like)": dict(K_DIA=150.0),
    "diamond 100 um thick": dict(T_DIA=100e-6),
    "cooling h = 2e4 W/m2K": dict(H=2e4),
    "silicon 50 um thick": dict(T_SI=50e-6),
}
res = {}
print(f"{'variant':62s} {'peak K':>7s} {'penalty':>8s} {'sheet MAE':>9s} {'sheet max':>9s} {'rel. to penalty':>15s}")
for name, ch in VARIANTS.items():
    vl.K_DIA, vl.T_DIA, vl.T_SI = ch.get("K_DIA", 2000.0), ch.get("T_DIA", 600e-6), ch.get("T_SI", 10e-6)
    h = ch.get("H", 1e5)
    dz, kap, ib = vl.z_grid()
    M0 = vl.fft_inverse(n, dz, kap, ib, 1.0 / vl.R_BOND, h)
    e, pen, peak = [], [], []
    for j in range(len(P)):
        G = vl.bond_conductance(V[j])
        A, b = vl.assemble(P[j], G, dz, kap, ib, h)
        T = vl.surface(vl.hypre_solve(A, b)[0], P[j], dz, kap)
        x0 = M0(b); T0 = vl.surface(x0, P[j], dz, kap)
        Td = x0.reshape(len(dz), n, n)[ib + 1]
        Ge = 1.0 / (vl.T_SI / (2 * vl.K_SI) + 1.0 / G + dz[ib + 1] / (2 * kap[ib + 1]))
        S = ((vl.K_SI * vl.T_SI / area) * Lap + sp.diags(Ge.ravel())).tocsc()
        Ts = spla.spsolve(S, (P[j] + Ge * Td).ravel()).reshape(n, n) + P[j] * vl.T_SI / (2 * vl.K_SI)
        e.append(Ts.max() - T.max()); pen.append(T.max() - T0.max()); peak.append(T.max())
    e, pen = np.array(e), np.array(pen)
    res[name] = dict(mean_peak_K=float(np.mean(peak)), mean_penalty_K=float(pen.mean()), sheet_peak_mae_K=float(np.abs(e).mean()),
                     sheet_peak_bias_K=float(e.mean()), sheet_peak_max_K=float(np.abs(e).max()),
                     sheet_mae_over_mean_penalty=float(np.abs(e).mean() / pen.mean()))
    r = res[name]
    print(f"{name:62s} {r['mean_peak_K']:7.2f} {r['mean_penalty_K']:8.2f} {r['sheet_peak_mae_K']:9.3f} {r['sheet_peak_max_K']:9.3f} {r['sheet_mae_over_mean_penalty']:15.2%}")
json.dump(res, open("../results/sheet_model_limits.json", "w"), indent=1)
