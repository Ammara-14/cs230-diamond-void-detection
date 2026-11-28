"""Training/validation temperatures for a range of void resistances (inverse check, robustness).

Same power maps and void discs as samples 0-2099 of the dataset; only the void resistance changes per
sample, log-uniform between 100 x and 3162 x the bond value. Finite volumes + hypre as before.

    python make_void_data_varres.py <start> <stop>   |   python make_void_data_varres.py merge
"""
import sys, glob, time
import numpy as np
import voidlib as vl
from metrics import load

SEED = 2026
if sys.argv[1] == "merge":
    parts = sorted(glob.glob("../data/voids_varres_*_*.npz"), key=lambda f: int(f.split("_")[-2]))
    dd = [np.load(f) for f in parts]
    np.savez_compressed("../data/voids_varres.npz", **{k: np.concatenate([x[k] for x in dd]) for k in dd[0].files})
    print("merged", len(parts), "parts"); sys.exit()
start, stop = int(sys.argv[1]), int(sys.argv[2])
d = load(); P, V = d["P"], d["V"]
dz, kap, ib = vl.z_grid()
T = np.zeros((stop - start, vl.N, vl.N), np.float32); fac = np.zeros(stop - start)
t0 = time.time()
for j, i in enumerate(range(start, stop)):
    fac[j] = 10 ** np.random.default_rng([SEED, i, 11]).uniform(2.0, 3.5)
    vl.VOID_FACTOR = fac[j]
    A, b = vl.assemble(P[i], vl.bond_conductance(V[i]), dz, kap, ib)
    T[j] = vl.surface(vl.hypre_solve(A, b)[0], P[i], dz, kap)
np.savez_compressed(f"../data/voids_varres_{start}_{stop}.npz", T=T, void_factor=fac)
print(f"done {start}-{stop} in {time.time() - t0:.0f} s; void factor {fac.min():.0f}-{fac.max():.0f}")
