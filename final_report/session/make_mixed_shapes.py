"""Training and validation voids of mixed shape, same power maps as voids.npz.

Indices 0-1799 train and 1800-2099 validation only. Test indices are never drawn.
Each sample uses one generator from inverse_robustness_data.py, chosen with
probability 1/3: the disc rasterizer, the equal-area ellipse, or the irregular
blob. Salt 11 keeps these draws off the test-set ellipse stream (salt 7).
Bond factor 1000. hypre, same grid as the dataset. T_perfect is not recomputed.

argv: start stop   (sample indices into the full 2400, half-open)
Writes voids_mixed_{start}_{stop}.npz with V, T, kind.
"""

def _p(rel):
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, rel)

import os, sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, _p("milestone_voids/code"))
import voidlib as vl
from metrics import load

START, STOP = int(sys.argv[1]), int(sys.argv[2])
assert STOP <= 2100, "test indices are excluded"
SEED = 2026
vl.VOID_FACTOR = 1000.0
d = load(_p("milestone_voids/data/voids.npz"))
n, ss = vl.N, 4
m = n * ss
x = (np.arange(m) + 0.5) * vl.L / m
X, Y = np.meshgrid(x, x, indexing="ij")
pd = lambda A, a0: (A - a0 + vl.L / 2) % vl.L - vl.L / 2
down = lambda F: F.reshape(n, ss, n, ss).mean(axis=(1, 3))
dz, kap, ib = vl.z_grid()
names = np.array(["disc", "ellipse", "irregular"])


def one(i):
    p = vl.sample_params(SEED, i)
    rng = np.random.default_rng([SEED, i, 11])
    kind = names[int(rng.integers(0, 3))]
    if kind == "disc":
        return vl.rasterize(p, n)[1], kind
    V = np.zeros((m, m))
    if kind == "ellipse":
        for x0, y0, r in p["voids"]:
            a, th = rng.uniform(1.5, 3.0), rng.uniform(0, np.pi)
            u = pd(X, x0) * np.cos(th) + pd(Y, y0) * np.sin(th)
            w = -pd(X, x0) * np.sin(th) + pd(Y, y0) * np.cos(th)
            V[(u / (r * np.sqrt(a))) ** 2 + (w / (r / np.sqrt(a))) ** 2 < 1] = 1.0
        return down(V), kind
    corr = rng.uniform(100e-6, 250e-6) / (vl.L / m)
    F = ndimage.gaussian_filter(rng.normal(size=(m, m)), corr, mode="wrap")
    V[F > np.quantile(F, 1 - rng.uniform(0.02, 0.15))] = 1.0
    return down(V), kind


def main():
    P = d["P"][START:STOP]
    V = np.zeros((len(P), n, n), np.float32)
    T = np.zeros_like(V)
    kind = []
    t0 = time.time()
    for j in range(len(P)):
        V[j], k = one(START + j)
        A, b = vl.assemble(P[j], vl.bond_conductance(V[j]), dz, kap, ib)
        T[j] = vl.surface(vl.hypre_solve(A, b)[0], P[j], dz, kap).astype(np.float32)
        kind.append(k)
        if j % 50 == 0:
            print(f"[{START}:{STOP}] {j}/{len(P)} {time.time()-t0:.0f}s", flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"voids_mixed_{START}_{STOP}.npz")
    np.savez_compressed(path, V=V, T=T, kind=np.array(kind), index0=START)
    print(f"wrote {path} kinds { {k: kind.count(k) for k in names} } ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
