"""Inverse check, stronger classical baseline: regularised model-based inversion (no training).

For each map, find the bond-resistance field R(x, y) = R_bond * 1000^u, 0 <= u <= 1, that makes the 2-D
silicon-sheet model reproduce the camera-pixel temperatures, with a total-variation penalty on u:

    minimise  1/2 * sum (camera(T_sheet(u)) - T_measured)^2  +  lam * TV(u)

solved with L-BFGS-B and an adjoint gradient (two 4,096-unknown sparse solves per evaluation). The weight
lam and the threshold on u that defines the mask are chosen per measurement condition on validation maps.

    python inverse_regularized.py <noise_K> <factor> [n_test] [n_val]
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
import voidlib as vl
from metrics import load, VAL, TEST
from inverse_common import fixed_measurement_coarse, diamond_top, mask_scores

noise, factor = float(sys.argv[1]), int(sys.argv[2])
n_test = int(sys.argv[3]) if len(sys.argv) > 3 else 100
n_val = int(sys.argv[4]) if len(sys.argv) > 4 else 20
key = f"noise{noise:g}_x{factor}"
n = vl.N; nc = n // factor
dz, kap, ib = vl.z_grid()
a_ser = vl.T_SI / (2 * vl.K_SI) + dz[ib + 1] / (2 * kap[ib + 1])
c_lat = vl.K_SI * vl.T_SI / (vl.L / n) ** 2
idx = np.arange(n * n).reshape(n, n)
rows = np.concatenate([idx.ravel()] * 4)
cols = np.concatenate([np.roll(idx, s, a).ravel() for s in (1, -1) for a in (0, 1)])
cLap = (c_lat * (sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(n * n, n * n)) + 4 * sp.eye(n * n))).tocsc()
LN = np.log(vl.VOID_FACTOR); EPS = 0.01
B = lambda F: F.reshape(nc, factor, nc, factor).mean(axis=(1, 3))
Bt = lambda r: np.repeat(np.repeat(r, factor, 0), factor, 1) / factor ** 2


MAXITER = int(os.environ.get("MAXITER", 60))


def invert(y, P, Td, lam, maxiter=None):
    maxiter = maxiter or MAXITER
    off = P * vl.T_SI / (2 * vl.K_SI)

    def fun(u):
        u = u.reshape(n, n)
        R = vl.R_BOND * np.exp(LN * u); Ge = 1.0 / (a_ser + R)
        lu = spla.splu(cLap + sp.diags(Ge.ravel(), format="csc"), permc_spec="MMD_AT_PLUS_A")
        Ts = lu.solve((P + Ge * Td).ravel()).reshape(n, n)
        r = B(Ts + off) - y
        mu = lu.solve(Bt(r).ravel()).reshape(n, n)
        g = mu * (Td - Ts) * (-Ge * Ge * R * LN)
        dx, dy = np.roll(u, -1, 0) - u, np.roll(u, -1, 1) - u
        ph = np.sqrt(dx * dx + dy * dy + EPS * EPS)
        g += lam * (-(dx + dy) / ph + np.roll(dx / ph, 1, 0) + np.roll(dy / ph, 1, 1))
        return 0.5 * (r * r).sum() + lam * (ph.sum() - EPS * n * n), g.ravel()

    res = minimize(fun, np.zeros(n * n), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * (n * n), options=dict(maxiter=maxiter, maxfun=2 * maxiter))
    return res.x.reshape(n, n), res.nfev


d = load()
sets = {}
for name, sl, m in (("val", VAL, n_val), ("test", TEST, n_test)):
    P = d["P"][sl][:m]
    sets[name] = dict(P=P, V=d["V"][sl][:m], Td=diamond_top(P), y=fixed_measurement_coarse(d["T"][sl], noise, factor, name)[:m])

LAMS = [float(v) for v in os.environ.get("LAMS", "0.003,0.03,0.3,3").split(",")]
THRS = np.linspace(0.02, 0.8, 40)
best = (-1,); tune = {}
t0 = time.time()
for lam in LAMS:
    U = np.stack([invert(sets["val"]["y"][j], sets["val"]["P"][j], sets["val"]["Td"][j], lam)[0] for j in range(n_val)])
    ious = [mask_scores(U > t, sets["val"]["V"])["iou"] for t in THRS]
    k = int(np.argmax(ious)); tune[lam] = (float(ious[k]), float(THRS[k]))
    print(f"[{key}] lam {lam:g}: val IoU {ious[k]:.3f} at u > {THRS[k]:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if ious[k] > best[0]:
        best = (ious[k], lam, THRS[k])
_, lam, thr = best
t1 = time.time(); nfev = []
U = np.empty((n_test, n, n))
for j in range(n_test):
    U[j], k = invert(sets["test"]["y"][j], sets["test"]["P"][j], sets["test"]["Td"][j], lam); nfev.append(k)
secs = (time.time() - t1) / n_test
res = dict(condition=key, n_test=n_test, n_val=n_val, lam=lam, threshold_u=float(thr), val_tuning={str(k): v for k, v in tune.items()},
           secs_per_map=secs, maxiter=MAXITER, function_evals_mean=float(np.mean(nfev)), test=mask_scores(U > thr, sets["test"]["V"]))
json.dump(res, open(f"../results/followup/inverse_regularized_{key}.json", "w"), indent=1)
np.savez_compressed(f"../results/followup/inverse_regularized_{key}_masks.npz", mask=U > thr, u=U.astype(np.float32))
print(f"[{key}] test ({n_test} maps): IoU {res['test']['iou']:.3f} precision {res['test']['precision']:.3f} recall {res['test']['recall']:.3f}; "
      f"lam {lam:g}, u > {thr:.2f}, {secs:.2f} s/map, {np.mean(nfev):.0f} evaluations")
