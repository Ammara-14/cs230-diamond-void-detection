"""Robustness test sets for the inverse check: the 300 test power maps with voids the networks never saw.

  disc_300x, disc_3000x : the test-set discs with a different void resistance (training used 1000 x bond)
  ellipse               : each disc replaced by an ellipse of the same area, aspect ratio 1.5-3, random angle
  irregular             : blobs from a thresholded smooth random field, 2-15% of the area, 1000 x bond

Same finite-volume + hypre solve as the dataset. Written to ../data/voids_robustness.npz.
"""
import time
import numpy as np
from scipy import ndimage
import voidlib as vl
from metrics import load, TEST

SEED = 2026
d = load(); P = d["P"][TEST]
n, ss = vl.N, 4; m = n * ss
x = (np.arange(m) + 0.5) * vl.L / m
X, Y = np.meshgrid(x, x, indexing="ij")
pd = lambda A, a0: (A - a0 + vl.L / 2) % vl.L - vl.L / 2
down = lambda F: F.reshape(n, ss, n, ss).mean(axis=(1, 3))
dz, kap, ib = vl.z_grid()


def void_map(kind, i):
    p = vl.sample_params(SEED, i); rng = np.random.default_rng([SEED, i, 7])
    V = np.zeros((m, m))
    if kind.startswith("disc"):
        return vl.rasterize(p, n)[1]
    if kind == "ellipse":
        for x0, y0, r in p["voids"]:
            a, th = rng.uniform(1.5, 3.0), rng.uniform(0, np.pi)
            u = pd(X, x0) * np.cos(th) + pd(Y, y0) * np.sin(th); w = -pd(X, x0) * np.sin(th) + pd(Y, y0) * np.cos(th)
            V[(u / (r * np.sqrt(a))) ** 2 + (w / (r / np.sqrt(a))) ** 2 < 1] = 1.0
    else:                                                               # irregular blobs
        corr = rng.uniform(100e-6, 250e-6) / (vl.L / m)                 # correlation length in fine pixels
        F = ndimage.gaussian_filter(rng.normal(size=(m, m)), corr, mode="wrap")
        V[F > np.quantile(F, 1 - rng.uniform(0.02, 0.15))] = 1.0
    return down(V)


out = {}
for kind, factor in (("disc_300x", 300.0), ("disc_3000x", 3000.0), ("ellipse", 1000.0), ("irregular", 1000.0)):
    vl.VOID_FACTOR = factor
    V = np.zeros_like(P); T = np.zeros_like(P); t0 = time.time()
    for j in range(len(P)):
        V[j] = void_map(kind, TEST.start + j)
        A, b = vl.assemble(P[j], vl.bond_conductance(V[j]), dz, kap, ib)
        T[j] = vl.surface(vl.hypre_solve(A, b)[0], P[j], dz, kap)
    out[f"V_{kind}"], out[f"T_{kind}"] = V.astype(np.float32), T.astype(np.float32)
    pen = T.max((1, 2)) - d["T_perfect"][TEST].max((1, 2))
    print(f"{kind:11s} void area {V.mean():.3f}  mean penalty {pen.mean():.1f} K  ({time.time() - t0:.0f} s)", flush=True)
np.savez_compressed("../data/voids_robustness.npz", **out)
